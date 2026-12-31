"""Select the final supervised training recipe from the tuning runs (validation macro-F1 ONLY).

    python scripts/select_config.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from utils import CONFIG_DIR, METRIC_DIR, RESULTS_DIR, load_json, save_json  # noqa: E402

KEYS = ["lr", "class_weighting", "none_frac", "ema", "aug_mode", "epochs", "patience", "weight_decay", "dropout",
        "batch_size"]


def main():
    rows = []
    for f in sorted(METRIC_DIR.glob("cnn_open7_s0_tune_*.json")):
        m = load_json(f)
        c = m["config"]
        c.setdefault("aug_mode", "rot")
        c.setdefault("ema", 0.0)
        rows.append({"run": f.stem.split("_")[-1], **{k: c.get(k) for k in KEYS},
                     "val_macro_f1": m["val"]["macro_f1"], "val_accuracy": m["val"]["accuracy"],
                     "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                     "train_seconds": m["train_seconds"]})
    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    df.to_csv(RESULTS_DIR / "cnn_tuning_validation.csv", index=False)
    best = df.iloc[0]
    cfg = {k: (None if pd.isna(best[k]) else best[k]) for k in KEYS}
    cfg["ema"] = float(cfg["ema"] or 0.0)
    cfg["aug_mode"] = cfg["aug_mode"] or "rot"  # runs a-d predate the option and used arbitrary rotation
    cfg["selected_from"] = f"tune_{best['run']}"
    cfg["selection_metric"] = "validation macro-F1 (known classes, open-set protocol, seed 0)"
    save_json(cfg, CONFIG_DIR / "final_supervised_config.json")
    print(df[["run", "lr", "class_weighting", "none_frac", "ema", "aug_mode", "val_macro_f1", "best_epoch",
              "epochs_run"]].to_string(index=False))
    print("selected:", cfg)


if __name__ == "__main__":
    main()
