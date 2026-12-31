"""Figures for the final report (IEEE two-column format) and the slides.

Only saved outputs are read here (no training). Each figure is written twice into figures/report/:
PDF (vector, used by LaTeX) and PNG at 300 dpi (used in the slides).

    python scripts/17_report_figures.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score  # noqa: E402

from utils import CLASSES_ALL, DATA_PROCESSED, DISPLAY, EXP_RESULT_DIR, FIG_DIR, RESULTS_DIR, SPLITS_DIR  # noqa: E402

OUT = FIG_DIR / "report"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COL_W, TEXT_W = 3.45, 7.16  # IEEE column / text width in inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", name)


def hgrid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")


# ----------------------------------------------------------------------------------------------
# Fig. 1 - one typical wafer map per class (closest to the class-mean failure map, training split)
# ----------------------------------------------------------------------------------------------
def wafer_rgb(x):
    """x: uint8 (2, S, S) -> RGB image. Channel 0 = wafer coverage, channel 1 = failing-die coverage."""
    wafer = x[0].astype(float) / 255.0
    fail = x[1].astype(float) / 255.0
    frac = np.where(wafer > 0, fail / np.maximum(wafer, 1e-6), 0.0).clip(0, 1)
    white, grey, dark = np.array([1, 1, 1.]), np.array([0.80, 0.81, 0.83]), np.array([0.06, 0.26, 0.51])
    die = (1 - frac)[..., None] * grey + frac[..., None] * dark
    return (1 - wafer)[..., None] * white + wafer[..., None] * die


def fig_examples():
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    counts = sp["failureType"].value_counts()
    fig, axes = plt.subplots(1, 9, figsize=(TEXT_W, 1.12))
    for ax, c in zip(axes, CLASSES_ALL):
        rows = sp.loc[(sp["split"] == "train") & (sp["failureType"] == c), "row"].values
        rows = np.sort(rng.choice(rows, min(1500, len(rows)), replace=False))
        F = np.asarray(X[rows])[:, 1].reshape(len(rows), -1).astype(np.float32) / 255.0
        mu = F.mean(0)
        sim = (F @ mu) / (np.linalg.norm(F, axis=1) * np.linalg.norm(mu) + 1e-9)
        ax.imshow(wafer_rgb(np.asarray(X[rows[int(np.argmax(sim))]])), interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        unknown = c in ("Donut", "Scratch")
        for s in ax.spines.values():
            s.set_visible(unknown)
            s.set_color(ORANGE), s.set_linewidth(1.2), s.set_linestyle((0, (3, 1.5)))
        ax.set_title(f"{DISPLAY[c]}\n$n$ = {counts[c]:,}" + ("\n(held out)" if unknown else "\n"),
                     fontsize=6.8, color=INK, pad=2, linespacing=1.15)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_wafer_examples")


# ----------------------------------------------------------------------------------------------
# Fig. 3 - CNN closed-set confusion matrix (row-normalised, test set, three seeds pooled)
# ----------------------------------------------------------------------------------------------
def fig_confusion():
    cm = np.zeros((9, 9))
    for s in (0, 1, 2):
        d = np.load(EXP_RESULT_DIR / f"cnn_closed9_s{s}_outputs.npz")
        cm += confusion_matrix(d["test_y"], d["test_logits"].argmax(1), labels=np.arange(9))
    cmn = 100 * cm / cm.sum(1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(COL_W, 2.95))
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=100)
    names = [DISPLAY[c] for c in CLASSES_ALL]
    for i in range(9):
        for j in range(9):
            v = cmn[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.3,
                        color="#ffffff" if v > 55 else INK)
    ax.set_xticks(range(9), names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(9), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_confusion_cnn")


# ----------------------------------------------------------------------------------------------
# Fig. 4 - ROC curves of the main unknown detectors (test set; CNN runs = seed 0)
# ----------------------------------------------------------------------------------------------
def fig_roc():
    def load_cnn(tag, method):
        z = np.load(EXP_RESULT_DIR / f"osr_scores_{tag}.npz", allow_pickle=True)
        return z[f"{method}|val"], z[f"{method}|test"], z[f"{method}|test_unk"]

    rf = np.load(EXP_RESULT_DIR / "conventional_open7_rf_hc_preds.npz", allow_pickle=True)
    curves = [
        ("RF (features), MSP", (rf["val_score"], rf["test_score"], rf["test_unk_score"]), BLUE, "-"),
        ("CNN, kNN distance", load_cnn("cnn_open7_s0", "kNN (k=10)"), ORANGE, (0, (5, 1.6))),
        ("CNN, MSP", load_cnn("cnn_open7_s0", "MSP"), AQUA, (0, (5, 1.4, 1.2, 1.4))),
        ("CNN, Mahalanobis", load_cnn("cnn_open7_s0", "Mahalanobis"), VIOLET, (0, (1.2, 1.2))),
        ("CAE, reconstruction error", load_cnn("cae_known_open7_s0", "AE reconstruction (MSE)"), RED, (0, (8, 2))),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    for name, (val, kn, un), col, ls in curves:
        y = np.r_[np.zeros(len(kn)), np.ones(len(un))]
        s = np.r_[kn, un]
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        ax.plot(fpr, tpr, color=col, linewidth=1.4, linestyle=ls, label=f"{name} ({auc:.3f})", zorder=3)
        thr = np.quantile(val, 0.95)  # operating point: 95 % of KNOWN validation wafers accepted
        ax.plot(np.mean(kn > thr), np.mean(un > thr), "o", ms=4.2, color=col, mec="#ffffff", mew=0.9, zorder=4)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
    ax.set_xlabel("False-rejection rate of known wafers (FPR)")
    ax.set_ylabel("Detection rate of unknown wafers (TPR)")
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", title="Detector (AUROC)", title_fontsize=6.5, handlelength=2.6, borderaxespad=0.2)
    save(fig, "fig_roc_unknown")


# ----------------------------------------------------------------------------------------------
# Fig. 5 - label efficiency: random init vs SimCLR init (mean +/- std over three seeds)
# ----------------------------------------------------------------------------------------------
def fig_label_efficiency():
    le = pd.read_csv(RESULTS_DIR / "label_efficiency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75))
    for ax, col, ylab in ((axes[0], "test_macro_f1", "Known-class macro-F1"),
                          (axes[1], "auroc_knn", "AUROC (kNN detector)")):
        for init, c, mk, lab in (("scratch", BLUE, "o", "Random init"), ("SimCLR", ORANGE, "s", "SimCLR init")):
            g = le[le["init"] == init].groupby("fraction")[col].agg(["mean", "std"]).reset_index()
            x = 100 * g["fraction"].values
            ax.errorbar(x, g["mean"], yerr=g["std"], color=c, marker=mk, ms=3.6, linewidth=1.3, capsize=2,
                        elinewidth=0.8, label=lab, mec="#ffffff", mew=0.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 20, 100], ["1", "5", "20", "100"])
        ax.minorticks_off()
        ax.set_xlabel("Labelled training data (%)")
        ax.set_ylabel(ylab)
        hgrid(ax)
    axes[0].legend(loc="lower right", handlelength=1.6)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_label_efficiency")


# ----------------------------------------------------------------------------------------------
# Slides only - class distribution and per-unknown-class detection rates
# ----------------------------------------------------------------------------------------------
def fig_class_counts():
    counts = sp["failureType"].value_counts().reindex(CLASSES_ALL)
    order = counts.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    cols = [ORANGE if c in ("Donut", "Scratch") else BLUE for c in order]
    ax.barh([DISPLAY[c] for c in order], counts[order].values, color=cols, height=0.62)
    ax.set_xscale("log")
    for i, c in enumerate(order):
        ax.text(counts[c] * 1.12, i, f"{counts[c]:,}", va="center", fontsize=7, color=INK2)
    ax.set_xlim(50, 1.2e6)
    ax.set_xlabel("Labelled wafers after de-duplication (log scale)")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.text(0.99, 0.04, "orange = held out as 'unknown'", transform=ax.transAxes, ha="right", fontsize=6.5, color=INK2)
    save(fig, "fig_class_counts")


def fig_unknown_rates():
    s = pd.read_csv(RESULTS_DIR / "unknown_detection_results" / "osr_summary.csv")
    pick = [("Random Forest (features)", "MSP", "RF, MSP"), ("SVM-RBF (features)", "SVM margin", "SVM, margin"),
            ("CNN (supervised)", "kNN (k=10)", "CNN, kNN"), ("CNN (supervised)", "MSP", "CNN, MSP"),
            ("CNN (supervised)", "Mahalanobis", "CNN, Mahalanobis"),
            ("CAE (known classes)", "AE reconstruction (MSE)", "CAE, recon. error")]
    rows = [s[(s.system == a) & (s.method == b)].iloc[0] for a, b, _ in pick]
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    y = np.arange(len(pick))[::-1]
    h = 0.36
    ax.barh(y + h / 2 + 0.01, [100 * r["Donut_detection_rate_mean"] for r in rows], height=h, color=BLUE, label="Donut")
    ax.barh(y - h / 2 - 0.01, [100 * r["Scratch_detection_rate_mean"] for r in rows], height=h, color=ORANGE,
            label="Scratch")
    ax.set_yticks(y, [p[2] for p in pick])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Unknown wafers flagged at the 95 % known-acceptance threshold (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right")
    save(fig, "fig_unknown_rates")


def fig_motivation():
    """Three test wafers and what the open-set CNN (seed 0, trained without Donut/Scratch) says about them."""
    from scipy.special import softmax
    from utils import KNOWN_CLASSES
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    d = np.load(EXP_RESULT_DIR / "cnn_open7_s0_outputs.npz")
    look = {}
    for part in ("test", "test_unk"):
        P = softmax(d[f"{part}_logits"].astype(float), 1)
        for r, p in zip(d[f"{part}_rows"], P):
            look[int(r)] = p
    # rows picked by hand from a contact sheet: a clean Edge-Ring, a clearly visible scratch, a ring-shaped donut
    picks = [(6763, "Edge-Ring (seen in training)"), (19362, "Scratch (never seen)"), (24214, "Donut (never seen)")]
    fig, axes = plt.subplots(1, 3, figsize=(5.4, 2.25))
    for ax, (row, truth) in zip(axes, picks):
        p = look[row]
        k = int(np.argmax(p))
        ax.imshow(wafer_rgb(np.asarray(X[row])), interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(truth, fontsize=8, color=INK, pad=3)
        ok = "correct" if "seen in" in truth else "wrong, no warning"
        ax.set_xlabel(f"CNN: {DISPLAY[KNOWN_CLASSES[k]]} (p = {p[k]:.2f})\n{ok}", fontsize=7.5, color=INK2, labelpad=3)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_motivation")


if __name__ == "__main__":
    fig_motivation()
    fig_examples()
    fig_confusion()
    fig_roc()
    fig_label_efficiency()
    fig_class_counts()
    fig_unknown_rates()
