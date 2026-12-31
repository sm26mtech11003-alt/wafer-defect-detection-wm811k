"""Train a neural classifier (CNN or MLP) and save everything needed for evaluation.

    python scripts/05_train_deep.py --protocol open7 --model cnn --seed 0
    python scripts/05_train_deep.py --protocol open7 --model cnn --seed 0 --init models/checkpoints/simclr_encoder.pt --tag-suffix simclr_ft
    python scripts/05_train_deep.py --protocol open7 --model cnn --seed 0 --train-fraction 0.05

Outputs (tag = <model>_<protocol>_s<seed>[_suffix]):
    models/checkpoints/<tag>.pt                  best checkpoint (validation macro-F1)
    experiments/logs/<tag>.log, <tag>_history.csv
    experiments/metrics/<tag>.json               val/test metrics, timing, size
    experiments/results/<tag>_outputs.npz        logits (+ penultimate features) for train-ref/val/test(/unknown)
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

from evaluate import classification_metrics, classification_report_text  # noqa: E402
from models import WaferCNN, WaferMLP, count_parameters  # noqa: E402
from train import predict, train_classifier  # noqa: E402
from utils import (CKPT_DIR, CLASSES_ALL, CLS_REPORT_DIR, CM_DIR, CONFIG_DIR, DATA_PROCESSED,  # noqa: E402
                   EXP_RESULT_DIR, KNOWN_CLASSES, LOG_DIR, METRIC_DIR, SPLITS_DIR, UNKNOWN_CLASSES,
                   environment_info, get_device, get_logger, save_json, set_seed)


def stratified_fraction(rows, labels, frac, seed):
    """Keep ``frac`` of every class (at least 5 wafers per class) - label-efficiency experiments."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        r = rows[labels == c]
        k = max(5, int(round(frac * len(r))))
        keep.append(rng.choice(r, size=min(k, len(r)), replace=False))
    return np.sort(np.concatenate(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["closed9", "open7"], default="open7")
    ap.add_argument("--model", choices=["cnn", "mlp"], default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--cw", default="sqrt", choices=["none", "sqrt", "inv"])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--none-frac", type=float, default=0.35,
                    help="fraction of 'none' training wafers sampled per epoch (random undersampling)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights used for evaluation (0 = off)")
    ap.add_argument("--aug-mode", default="rot", choices=["rot", "d4", "d4rot"])
    ap.add_argument("--min-steps-per-epoch", type=int, default=0,
                    help="minimum optimisation steps per epoch (with-replacement sampling for tiny training sets)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--init", default=None, help="SSL encoder checkpoint to initialise the CNN encoder")
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--none-cap-subset", action="store_true",
                    help="train on the same 'none'-capped subset used by the conventional models")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tag = f"{args.model}_{args.protocol}_s{args.seed}"
    if args.train_fraction < 1.0:
        tag += f"_frac{args.train_fraction:g}"
    if args.none_cap_subset:
        tag += "_cap20k"
    if args.tag_suffix:
        tag += f"_{args.tag_suffix}"
    if (METRIC_DIR / f"{tag}.json").exists() and not args.force:
        print(f"{tag} already done - skipping (use --force to retrain)")
        return
    log = get_logger(tag, LOG_DIR / f"{tag}.log")
    set_seed(args.seed)
    device = get_device()

    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    classes = CLASSES_ALL if args.protocol == "closed9" else KNOWN_CLASSES
    cidx = {c: i for i, c in enumerate(classes)}
    inset = sp["failureType"].isin(classes)
    rows = {s: sp.loc[(sp["split"] == s) & inset, "row"].values for s in ("train", "val", "test")}
    if args.protocol == "open7":
        for s in ("val", "test"):
            rows[s + "_unk"] = sp.loc[(sp["split"] == s) & sp["failureType"].isin(UNKNOWN_CLASSES), "row"].values
    lab = sp.set_index("row")["failureType"]
    if args.none_cap_subset:
        sub = np.load(SPLITS_DIR / "conventional_train_subset_rows_cap20000.npy")
        rows["train"] = np.intersect1d(rows["train"], sub)
    if args.train_fraction < 1.0:
        rows["train"] = stratified_fraction(rows["train"], lab[rows["train"]].values, args.train_fraction, args.seed)
    # reference set for feature-space detectors: defective train wafers + capped 'none' subset
    sub = np.load(SPLITS_DIR / "conventional_train_subset_rows_cap20000.npy")
    rows["train_ref"] = np.intersect1d(rows["train"], sub) if args.train_fraction == 1.0 else rows["train"]
    y = {k: np.array([cidx.get(lab[r], -1) for r in v]) for k, v in rows.items()}

    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    X_tr = torch.from_numpy(np.ascontiguousarray(X[rows["train"]])).to(device)
    X_va = np.ascontiguousarray(X[rows["val"]])
    log.info(f"{tag}: device={device} sizes " + ", ".join(f"{k}={len(v)}" for k, v in rows.items()))

    model = (WaferCNN(len(classes), dropout=args.dropout) if args.model == "cnn"
             else WaferMLP(len(classes), dropout=args.dropout)).to(device)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")
        sd = sd.get("encoder_state_dict", sd)
        model.encoder.load_state_dict(sd, strict=True)
        log.info(f"encoder initialised from {args.init}")
    cfg = {"tag": tag, "protocol": args.protocol, "model": args.model, "seed": args.seed, "epochs": args.epochs,
           "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.wd, "class_weighting": args.cw,
           "dropout": args.dropout, "patience": args.patience, "augment": not args.no_augment,
           "none_frac": args.none_frac, "channels_last": True, "ema": args.ema, "aug_mode": args.aug_mode,
           "min_steps_per_epoch": args.min_steps_per_epoch,
           "warmup_epochs": 1, "init": args.init, "train_fraction": args.train_fraction,
           "none_cap_subset": args.none_cap_subset, "optimizer": "AdamW", "schedule": "warmup+cosine",
           "loss": "class-weighted cross-entropy", "amp": "bfloat16", "n_params": count_parameters(model),
           "classes": classes, "environment": environment_info()}
    save_json(cfg, CONFIG_DIR / f"{tag}.json")
    ckpt = CKPT_DIR / f"{tag}.pt"
    res = train_classifier(model, X_tr, y["train"], X_va, y["val"], classes, cfg, device, log, ckpt)
    pd.DataFrame(res["history"]).to_csv(LOG_DIR / f"{tag}_history.csv", index=False)

    # ---------------- evaluation ----------------
    out = {}
    for k in rows:
        Xk = X_tr if k == "train" else np.ascontiguousarray(X[rows[k]])
        if k == "train":
            continue
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        L, Fe = predict(model, Xk, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if k == "test":
            gpu_ms = 1000 * (time.perf_counter() - t0) / len(Xk)
        out[f"{k}_logits"] = L.astype(np.float32)
        out[f"{k}_features"] = Fe.astype(np.float16)
        out[f"{k}_y"] = y[k]
        out[f"{k}_rows"] = rows[k]
    # CPU latency on 2,000 test wafers (comparable with the scikit-learn models)
    model_cpu = (WaferCNN(len(classes), dropout=args.dropout) if args.model == "cnn"
                 else WaferMLP(len(classes), dropout=args.dropout))
    model_cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    xs = np.ascontiguousarray(X[rows["test"][:2000]])
    t0 = time.perf_counter()
    predict(model_cpu, xs, torch.device("cpu"), batch_size=500, features=False)
    cpu_ms = 1000 * (time.perf_counter() - t0) / len(xs)

    mv = classification_metrics(y["val"], out["val_logits"].argmax(1), classes)
    mt = classification_metrics(y["test"], out["test_logits"].argmax(1), classes)
    size_mb = ckpt.stat().st_size / 2 ** 20
    metrics = {"tag": tag, "config": {k: v for k, v in cfg.items() if k != "environment"}, "val": mv, "test": mt,
               "best_epoch": res["best_epoch"], "epochs_run": len(res["history"]),
               "train_seconds": res["train_seconds"], "gpu_inference_ms_per_wafer": gpu_ms,
               "cpu_inference_ms_per_wafer": cpu_ms, "checkpoint_mb": size_mb, "n_params": cfg["n_params"],
               "n_train": int(len(y["train"]))}
    save_json(metrics, METRIC_DIR / f"{tag}.json")
    np.savez_compressed(EXP_RESULT_DIR / f"{tag}_outputs.npz", **out)
    (CLS_REPORT_DIR / f"{tag}.txt").write_text(
        f"{tag}\n\nTEST\n" + classification_report_text(y["test"], out["test_logits"].argmax(1), classes),
        encoding="utf-8")
    pd.DataFrame(mt["confusion_matrix"], index=classes, columns=classes).to_csv(CM_DIR / f"{tag}.csv")
    log.info(f"{tag} TEST macroF1={mt['macro_f1']:.4f} acc={mt['accuracy']:.4f} | best epoch {res['best_epoch']} "
             f"| train {res['train_seconds']:.0f}s | GPU {gpu_ms:.3f} ms/wafer, CPU {cpu_ms:.2f} ms/wafer")


if __name__ == "__main__":
    main()
