"""Supplementary: leave-one-class-out (LOCO) unknown detection with conventional models (CPU).

For every defect class u, the 8 other classes are 'known': a gradient-boosting classifier (best closed-set
configuration) and a kNN distance detector are fitted on handcrafted features of known training wafers; the
threshold is the 95th percentile of KNOWN validation scores; test = known test wafers + test wafers of class u.

    python scripts/14_loco_conventional.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from evaluate import osr_metrics, threshold_from_known_val  # noqa: E402
from utils import CLASSES_ALL, DATA_PROCESSED, DISPLAY, GLOBAL_SEED, LOG_DIR, OSR_DIR, SPLITS_DIR, get_logger  # noqa: E402
from visualization import BLUE, ORANGE, save_fig  # noqa: E402


def main():
    log = get_logger("loco", LOG_DIR / "14_loco_conventional.log")
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    sub = set(np.load(SPLITS_DIR / "conventional_train_subset_rows_cap20000.npy").tolist())
    F = np.load(DATA_PROCESSED / "features_handcrafted.npy")
    rows = []
    for u in [c for c in CLASSES_ALL if c != "none"]:
        known = [c for c in CLASSES_ALL if c != u]
        cid = {c: i for i, c in enumerate(known)}
        tr = sp[(sp.split == "train") & sp.failureType.isin(known) & sp.row.isin(sub)]
        va = sp[(sp.split == "val") & sp.failureType.isin(known)]
        te = sp[(sp.split == "test") & sp.failureType.isin(known)]
        tu = sp[(sp.split == "test") & (sp.failureType == u)]
        sc = StandardScaler().fit(F[tr.row.values])
        Xtr, Xva, Xte, Xtu = (sc.transform(F[d.row.values]) for d in (tr, va, te, tu))
        clf = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=63, max_iter=400, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                             random_state=GLOBAL_SEED).fit(Xtr, tr.failureType.map(cid).values)
        msp = {k: 1 - clf.predict_proba(X).max(1) for k, X in (("va", Xva), ("te", Xte), ("tu", Xtu))}
        nn = NearestNeighbors(n_neighbors=10, n_jobs=8).fit(Xtr)
        knn = {k: nn.kneighbors(X)[0][:, -1] for k, X in (("va", Xva), ("te", Xte), ("tu", Xtu))}
        for name, S in (("HGB MSP", msp), ("kNN distance", knn)):
            om = osr_metrics(S["te"], S["tu"])
            thr = threshold_from_known_val(S["va"])
            rows.append({"held_out_class": u, "n_unknown_test": len(tu), "detector": name, "auroc": om["auroc"],
                         "fpr95": om["fpr95"], "detection_rate_at_val_thr": float(np.mean(S["tu"] > thr))})
            log.info(f"LOCO {u:10s} {name:13s} AUROC={om['auroc']:.4f} FPR95={om['fpr95']:.4f} "
                     f"det@thr={rows[-1]['detection_rate_at_val_thr']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OSR_DIR / "loco_conventional.csv", index=False)
    import matplotlib.pyplot as plt
    piv = df.pivot(index="held_out_class", columns="detector", values="auroc").reindex([c for c in CLASSES_ALL if c != "none"])
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    x = np.arange(len(piv))
    for k, (d, col) in enumerate(zip(["HGB MSP", "kNN distance"], [BLUE, ORANGE])):
        ax.bar(x + (k - 0.5) * 0.38, piv[d].values, width=0.36, color=col, label=d, edgecolor="white")
    ax.axhline(0.5, color="#898781", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[c] for c in piv.index])
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("AUROC (held-out class vs known)")
    ax.set_title("Leave-one-class-out novelty detection with handcrafted features (conventional pipeline)")
    ax.legend(ncol=2, loc="lower right")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "osr_loco_conventional")
    print(piv.round(4))


if __name__ == "__main__":
    main()
