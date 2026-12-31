"""Convolutional autoencoders.

  --mode known : CAE trained on KNOWN-class training wafers (sqrt class-balanced sampling).
                 Its reconstruction error is the reconstruction-based unknown-defect detector.
  --mode pool  : CAE trained on the UNLABELLED SSL pool (no labels at all) - a reconstruction-based
                 self-supervised baseline.  Its 128-D code is evaluated with a linear probe and with
                 feature-space detectors, exactly like the SimCLR encoder.

    python scripts/06_autoencoder.py --mode known
    python scripts/06_autoencoder.py --mode pool
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from evaluate import classification_metrics  # noqa: E402
from models import ConvAutoencoder, count_parameters  # noqa: E402
from self_supervised import train_linear_probe  # noqa: E402
from train import reconstruction_errors, train_autoencoder  # noqa: E402
from utils import (CKPT_DIR, CONFIG_DIR, DATA_PROCESSED, EXP_RESULT_DIR, KNOWN_CLASSES, LOG_DIR,  # noqa: E402
                   METRIC_DIR, SPLITS_DIR, UNKNOWN_CLASSES, environment_info, get_device, get_logger, save_json,
                   set_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["known", "pool"], default="known")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    tag = f"cae_{args.mode}_open7_s{args.seed}"
    if (METRIC_DIR / f"{tag}.json").exists() and not args.force:
        print(f"{tag} exists - skipping")
        return
    log = get_logger(tag, LOG_DIR / f"{tag}.log")
    set_seed(args.seed)
    device = get_device()
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    cidx = {c: i for i, c in enumerate(KNOWN_CLASSES)}
    known = sp["failureType"].isin(KNOWN_CLASSES)
    unk = sp["failureType"].isin(UNKNOWN_CLASSES)
    rows = {"train": sp.loc[(sp.split == "train") & known, "row"].values,
            "val": sp.loc[(sp.split == "val") & known, "row"].values,
            "test": sp.loc[(sp.split == "test") & known, "row"].values,
            "val_unk": sp.loc[(sp.split == "val") & unk, "row"].values,
            "test_unk": sp.loc[(sp.split == "test") & unk, "row"].values}
    sub = np.load(SPLITS_DIR / "conventional_train_subset_rows_cap20000.npy")
    rows["train_ref"] = np.intersect1d(rows["train"], sub)
    lab = sp.set_index("row")["failureType"]
    y = {k: np.array([cidx.get(lab[r], -1) for r in v]) for k, v in rows.items()}
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")

    if args.mode == "known":
        X_tr = torch.from_numpy(np.ascontiguousarray(X[rows["train"]])).to(device)
        y_tr = y["train"]
    else:
        pool = np.load(DATA_PROCESSED / "ssl_pool_64.npy")
        X_tr = torch.from_numpy(pool).to(device)
        y_tr = None
    X_va = np.ascontiguousarray(X[rows["val"]])
    ae = ConvAutoencoder().to(device)
    cfg = {"tag": tag, "mode": args.mode, "seed": args.seed, "epochs": args.epochs, "batch_size": 256,
           "steps_per_epoch": 300, "lr": 1e-3, "weight_decay": 1e-5, "augment": True, "patience": 6,
           "loss": "binary cross-entropy (both channels)", "latent_dim": 128, "n_params": count_parameters(ae),
           "sampling": "sqrt class-balanced" if args.mode == "known" else "uniform (unlabelled)",
           "environment": environment_info()}
    save_json(cfg, CONFIG_DIR / f"{tag}.json")
    log.info(f"{tag}: train={len(X_tr)} params={cfg['n_params']}")
    res = train_autoencoder(ae, X_tr, y_tr, X_va, cfg, device, log, CKPT_DIR / f"{tag}.pt")
    pd.DataFrame(res["history"]).to_csv(LOG_DIR / f"{tag}_history.csv", index=False)
    del X_tr
    torch.cuda.empty_cache()

    out = {}
    for k in ("train_ref", "val", "test", "val_unk", "test_unk"):
        r = reconstruction_errors(ae, np.ascontiguousarray(X[rows[k]]), device)
        for m in ("mse_all", "mse_fail", "bce_all"):
            out[f"{k}_{m}"] = r[m].astype(np.float32)
        out[f"{k}_features"] = r["latent"].astype(np.float16)
        out[f"{k}_y"] = y[k]
        out[f"{k}_rows"] = rows[k]
    metrics = {"tag": tag, "config": {k: v for k, v in cfg.items() if k != "environment"},
               "best_epoch": res["best_epoch"], "best_val_bce": res["best_val_loss"],
               "train_seconds": res["train_seconds"],
               "mean_mse": {k: float(out[f"{k}_mse_all"].mean()) for k in ("val", "test", "val_unk", "test_unk")}}

    # linear probe on the frozen 128-D code (gives logits -> output-space detectors as well)
    full_tr = reconstruction_errors(ae, np.ascontiguousarray(X[rows["train"]]), device)["latent"]
    lin, (mu, sd), pinfo = train_linear_probe(full_tr, y["train"], out["val_features"].astype(np.float32),
                                              y["val"], len(KNOWN_CLASSES), device, KNOWN_CLASSES, seed=args.seed)
    with torch.no_grad():
        for k in ("val", "test", "val_unk", "test_unk"):
            f = (out[f"{k}_features"].astype(np.float32) - mu) / sd
            out[f"{k}_logits"] = lin(torch.tensor(f, device=device)).float().cpu().numpy()
    metrics["linear_probe"] = {"info": pinfo,
                               "val": classification_metrics(y["val"], out["val_logits"].argmax(1), KNOWN_CLASSES),
                               "test": classification_metrics(y["test"], out["test_logits"].argmax(1), KNOWN_CLASSES)}
    save_json(metrics, METRIC_DIR / f"{tag}.json")
    np.savez_compressed(EXP_RESULT_DIR / f"{tag}_outputs.npz", **out)
    log.info(f"{tag} done: best epoch {res['best_epoch']}, mean MSE known-test {metrics['mean_mse']['test']:.5f} "
             f"unknown-test {metrics['mean_mse']['test_unk']:.5f}; linear probe test macroF1 "
             f"{metrics['linear_probe']['test']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
