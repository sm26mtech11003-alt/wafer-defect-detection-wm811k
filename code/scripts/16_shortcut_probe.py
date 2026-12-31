"""Supplementary: what do the representations encode?  Linear (ridge) probes predicting nuisance properties
(log number of dies = product / wafer outline; failing-die ratio) from frozen features of the supervised CNN and
of the SimCLR encoder.  Fitted on the training reference wafers, R^2 reported on the known test wafers.

    python scripts/16_shortcut_probe.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from utils import EXP_RESULT_DIR, OSR_DIR, SPLITS_DIR  # noqa: E402


def main():
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv").set_index("row")
    rows = []
    for tag, name in (("cnn_open7_s0", "Supervised CNN (seed 0)"), ("simclr_linear_open7_s0", "SimCLR encoder (frozen)"),
                      ("cnn_open7_s0_simclr_ft", "SimCLR-init CNN, fine-tuned (seed 0)"),
                      ("cae_pool_open7_s0", "CAE-pool encoder (frozen)")):
        f = EXP_RESULT_DIR / f"{tag}_outputs.npz"
        if not f.exists():
            continue
        d = np.load(f)
        Xtr, Xte = d["train_ref_features"].astype(np.float32), d["test_features"].astype(np.float32)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        for target in ("log_n_dies", "fail_ratio"):
            def y(rows_):
                v = sp.loc[rows_, "n_dies"].values if target == "log_n_dies" else sp.loc[rows_, "fail_ratio"].values
                return np.log(v) if target == "log_n_dies" else v
            m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Xtr, y(d["train_ref_rows"]))
            rows.append({"representation": name, "target": target,
                         "test_R2": r2_score(y(d["test_rows"]), m.predict(Xte))})
    df = pd.DataFrame(rows).pivot(index="representation", columns="target", values="test_R2")
    df.to_csv(OSR_DIR / "representation_nuisance_probe.csv")
    print(df.round(4))


if __name__ == "__main__":
    main()
