"""SimCLR self-supervised pre-training on unlabelled wafers + frozen-feature evaluation.

    python scripts/07_ssl_simclr.py --epochs 50            # pre-train (resumable) + linear probe
Fine-tuning of the pre-trained encoder is done with scripts/05_train_deep.py --init ...

Outputs
    models/checkpoints/simclr_pretrain.pt   (model + optimiser state, resumable)
    models/checkpoints/simclr_encoder.pt    (encoder weights only, for fine-tuning)
    experiments/logs/simclr_pretrain.log, simclr_pretrain_history.csv
    experiments/results/simclr_linear_open7_s0_outputs.npz  (linear-probe logits + frozen features)
    experiments/metrics/simclr_linear_open7_s0.json
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from evaluate import classification_metrics  # noqa: E402
from models import SimCLR, count_parameters  # noqa: E402
from self_supervised import encode, pretrain_simclr, train_linear_probe  # noqa: E402
from utils import (CKPT_DIR, CONFIG_DIR, DATA_PROCESSED, EXP_RESULT_DIR, KNOWN_CLASSES, LOG_DIR,  # noqa: E402
                   METRIC_DIR, SPLITS_DIR, UNKNOWN_CLASSES, environment_info, get_device, get_logger, save_json,
                   set_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="simclr", help="prefix of checkpoints/logs (use another tag for smoke tests)")
    ap.add_argument("--pool-limit", type=int, default=0, help="use only the first N pool wafers (0 = all)")
    args = ap.parse_args()
    T = args.tag
    log = get_logger(T, LOG_DIR / f"{T}_pretrain.log")
    set_seed(args.seed)
    device = get_device()

    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    cidx = {c: i for i, c in enumerate(KNOWN_CLASSES)}
    known, unk = sp["failureType"].isin(KNOWN_CLASSES), sp["failureType"].isin(UNKNOWN_CLASSES)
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

    model = SimCLR().to(device)
    cfg = {"method": "SimCLR", "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
           "weight_decay": 1e-4, "temperature": args.tau, "warmup_epochs": 3, "seed": args.seed,
           "projector": "256-512-128 MLP", "encoder": "WaferEncoder (same as supervised CNN)",
           "augmentations": "rotation U(-180,180) + isotropic shrink 0.92-1.0, horizontal flip, die noise "
                            "(salt <=2%, failing-die dropout <=30%); NO crop / translation / colour jitter",
           "pretraining_data": "SSL pool: 150,000 unlabelled wafers (no labels used)",
           "checkpoint_selection": "final epoch (fixed schedule, no label-based selection)",
           "n_params_encoder": count_parameters(model.encoder), "n_params_total": count_parameters(model),
           "environment": environment_info()}
    save_json(cfg, CONFIG_DIR / f"{T}_pretrain.json")
    ckpt = CKPT_DIR / f"{T}_pretrain.pt"
    done = False
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        done = st.get("epoch", 0) >= args.epochs
        if done:
            model.load_state_dict(st["model_state_dict"])
            log.info(f"pre-training already complete ({st['epoch']} epochs) - reusing checkpoint")
    if not done:
        pool = np.load(DATA_PROCESSED / "ssl_pool_64.npy", mmap_mode="r")
        pool = np.ascontiguousarray(pool[:args.pool_limit] if args.pool_limit else pool)
        rng = np.random.default_rng(0)
        mon_tr = np.sort(rng.choice(rows["train"], 10000, replace=False))
        mon_va = np.sort(rng.choice(rows["val"], 5000, replace=False))
        monitor = (np.ascontiguousarray(X[mon_tr]), np.array([cidx[lab[r]] for r in mon_tr]),
                   np.ascontiguousarray(X[mon_va]), np.array([cidx[lab[r]] for r in mon_va]))
        log.info(f"SimCLR pre-training on {len(pool)} unlabelled wafers, batch {args.batch_size}, "
                 f"{args.epochs} epochs")
        res = pretrain_simclr(model, pool, cfg, device, log, ckpt, monitor=monitor)
        pd.DataFrame(res["history"]).to_csv(LOG_DIR / f"{T}_pretrain_history.csv", index=False)
        del pool
    torch.save({"encoder_state_dict": model.encoder.state_dict()}, CKPT_DIR / f"{T}_encoder.pt")

    # ---------------- frozen-feature evaluation (linear probe) ----------------
    tag = f"{T}_linear_open7_s{args.seed}"
    enc = model.encoder
    feats = {k: encode(enc, np.ascontiguousarray(X[v]), device) for k, v in rows.items()}
    t0 = time.perf_counter()
    lin, (mu, sd), pinfo = train_linear_probe(feats["train"], y["train"], feats["val"], y["val"],
                                              len(KNOWN_CLASSES), device, KNOWN_CLASSES, seed=args.seed)
    probe_s = time.perf_counter() - t0
    out = {}
    with torch.no_grad():
        for k in ("val", "test", "val_unk", "test_unk"):
            out[f"{k}_logits"] = lin(torch.tensor((feats[k] - mu) / sd, device=device)).float().cpu().numpy()
    for k in ("train_ref", "val", "test", "val_unk", "test_unk"):
        out[f"{k}_features"] = feats[k].astype(np.float16)
        out[f"{k}_y"] = y[k]
        out[f"{k}_rows"] = rows[k]
    mv = classification_metrics(y["val"], out["val_logits"].argmax(1), KNOWN_CLASSES)
    mt = classification_metrics(y["test"], out["test_logits"].argmax(1), KNOWN_CLASSES)
    save_json({"tag": tag, "val": mv, "test": mt, "probe": pinfo, "probe_seconds": probe_s,
               "pretrain_config": {k: v for k, v in cfg.items() if k != "environment"}}, METRIC_DIR / f"{tag}.json")
    np.savez_compressed(EXP_RESULT_DIR / f"{tag}_outputs.npz", **out)
    log.info(f"{tag}: linear probe val macroF1={mv['macro_f1']:.4f} test macroF1={mt['macro_f1']:.4f} "
             f"acc={mt['accuracy']:.4f}")


if __name__ == "__main__":
    main()
