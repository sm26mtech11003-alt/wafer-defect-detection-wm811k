"""Methodology diagrams (pipeline, CNN architecture, open-set decision rule, SimCLR) for report and slides.

    python scripts/10_diagrams.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from visualization import AQUA, BLUE, INK, INK2, MUTED, ORANGE, save_fig  # noqa: E402

FILL = {"data": "#eaf2fd", "proc": "#f3f2ee", "model": "#cde2fb", "ssl": "#fde9e0", "osr": "#dff4ec", "out": "#ffffff"}
EDGE = {"data": BLUE, "proc": MUTED, "model": BLUE, "ssl": ORANGE, "osr": AQUA, "out": INK2}


def box(ax, x, y, w, h, text, kind="proc", fs=8.2, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", linewidth=1.1,
                                edgecolor=EDGE[kind], facecolor=FILL[kind]))
    lines = text.split("\n")
    rng = ax.get_ylim()[1] - ax.get_ylim()[0]
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h - 0.033 * rng, lines[0], ha="center", va="top", fontsize=fs + 0.6,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.088 * rng, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs,
                color=INK2, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold")


def arrow(ax, x1, y1, x2, y2, color=MUTED, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, linewidth=1.2,
                                 color=color, linestyle=ls, shrinkA=1, shrinkB=1))


def pipeline():
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 1.3)
    ax.set_ylim(0, 0.66)
    ax.axis("off")
    # row 1: data
    box(ax, 0.01, 0.50, 0.17, 0.14, "WM-811K (Kaggle)\n811,457 wafer maps\n172,950 labelled\n638,507 unlabelled", "data")
    box(ax, 0.21, 0.50, 0.19, 0.14, "Safe loading + EDA\nrestricted unpickler\nvalidation, hashing\n632 map sizes, 9 classes", "proc")
    box(ax, 0.43, 0.50, 0.21, 0.14, "Leakage control\nremove 28 conflicting + 3,238\nduplicate copies; lot components\nstratified group split 60/20/20", "proc")
    box(ax, 0.67, 0.50, 0.20, 0.14, "Representations\n2 x 64 x 64 area-resampled\ncoverage maps (mask, fail)\n+ 90 handcrafted features", "proc")
    box(ax, 0.90, 0.50, 0.19, 0.14, "Open-set protocol\nknown: 7 classes\nunknown: Donut, Scratch\n(never seen in training)", "osr")
    for x1, x2 in ((0.18, 0.21), (0.40, 0.43), (0.64, 0.67), (0.87, 0.90)):
        arrow(ax, x1, 0.57, x2, 0.57)
    # row 2: models
    box(ax, 0.01, 0.25, 0.25, 0.17, "Conventional ML\nKNN, SVM (RBF), Decision Tree,\nRandom Forest, Gradient Boosting,\nLogistic Regression, MLP\non handcrafted / PCA / pixel inputs", "model")
    box(ax, 0.29, 0.25, 0.22, 0.17, "Deep supervised\nCNN (8 conv, 1.2 M params)\nMLP on 2 x 32 x 32 maps\nclass-balanced sampling,\nrotation/flip augmentation", "model")
    box(ax, 0.54, 0.25, 0.20, 0.17, "Conv. autoencoder\ntrained on known classes\nreconstruction error\n= novelty score", "model")
    box(ax, 0.77, 0.25, 0.25, 0.17, "Self-supervised (SimCLR)\n150k unlabelled wafers, no labels\nNT-Xent, wafer-safe augmentations\n-> linear probe / fine-tuning", "ssl")
    box(ax, 1.05, 0.25, 0.23, 0.17, "Baseline SSL\nautoencoder pre-trained on\nthe same unlabelled pool\n-> linear probe", "ssl")
    arrow(ax, 0.78, 0.50, 0.13, 0.42)
    arrow(ax, 0.78, 0.50, 0.40, 0.42)
    arrow(ax, 0.78, 0.50, 0.64, 0.42)
    arrow(ax, 0.78, 0.50, 0.895, 0.42, color=ORANGE)
    arrow(ax, 0.78, 0.50, 1.165, 0.42, color=ORANGE)
    # row 3: scoring + decision
    box(ax, 0.14, 0.03, 0.40, 0.15, "Unknown-defect scores s(x)  (higher = more novel)\nMSP, entropy, energy, max-logit (output space)\nMahalanobis, kNN distance (feature space)\nautoencoder reconstruction error", "osr")
    box(ax, 0.58, 0.03, 0.30, 0.15, "Decision rule\nthreshold t = 95th percentile of\nKNOWN validation scores (no unknowns)\ns(x) > t -> flag 'unknown defect'", "osr")
    box(ax, 0.92, 0.03, 0.36, 0.15, "Evaluation\nknown classes: accuracy, macro/weighted F1\nunknown detection: AUROC, AUPR, FPR95,\nprecision/recall/F1, open-set macro-F1", "out")
    for xs in (0.135, 0.40, 0.64, 0.895, 1.165):
        arrow(ax, xs, 0.25, 0.34, 0.18, color=MUTED)
    arrow(ax, 0.54, 0.105, 0.58, 0.105)
    arrow(ax, 0.88, 0.105, 0.92, 0.105)
    save_fig(fig, "method_pipeline")


def cnn_architecture():
    fig, ax = plt.subplots(figsize=(13, 3.3))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    stages = [("Input\n2 x 64 x 64\nmask + fail", 0.5, 1.6, "data"),
              ("Stage 1\n2 x [3x3 conv-BN-ReLU]\n32 ch, 64 x 64\nmax-pool 2", 2.1, 2.2, "model"),
              ("Stage 2\n2 x [3x3 conv-BN-ReLU]\n64 ch, 32 x 32\nmax-pool 2", 4.15, 2.0, "model"),
              ("Stage 3\n2 x [3x3 conv-BN-ReLU]\n128 ch, 16 x 16\nmax-pool 2", 6.1, 1.8, "model"),
              ("Stage 4\n2 x [3x3 conv-BN-ReLU]\n256 ch, 8 x 8", 7.95, 1.6, "model"),
              ("Global avg.\npool -> h(x)\n256-D feature", 9.75, 1.4, "osr"),
              ("Dropout 0.3\nLinear 256->K\nsoftmax", 11.35, 1.4, "out")]
    xs = [0.2, 1.9, 4.0, 6.0, 7.95, 9.7, 11.35]
    ws = [1.3, 1.85, 1.75, 1.7, 1.55, 1.4, 1.5]
    for (t, _, h, kind), x, w in zip(stages, xs, ws):
        box(ax, x, 1.65 - h / 2, w, h, t, kind, fs=7.8)
    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + ws[i], 1.65, xs[i + 1], 1.65)
    ax.text(6.5, 0.1, "Receptive field of stage-4 units ~ 68 px > 64 px: every feature sees the whole wafer (centre vs. edge "
            "context); global pooling makes h(x) insensitive to the angular position of a cluster.  1.17 M parameters.",
            ha="center", fontsize=8, color=INK2)
    save_fig(fig, "method_cnn_architecture")


def simclr_diagram():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    box(ax, 0.1, 1.2, 1.6, 1.0, "Unlabelled\nwafer x", "data", fs=8)
    box(ax, 2.2, 2.05, 2.2, 1.0, "view 1: t(x)\nrotate, flip, shrink,\ndie noise", "ssl", fs=7.6)
    box(ax, 2.2, 0.35, 2.2, 1.0, "view 2: t'(x)\nrotate, flip, shrink,\ndie noise", "ssl", fs=7.6)
    box(ax, 4.9, 2.05, 1.7, 1.0, "encoder f\n(CNN, shared)", "model", fs=7.8)
    box(ax, 4.9, 0.35, 1.7, 1.0, "encoder f\n(CNN, shared)", "model", fs=7.8)
    box(ax, 7.0, 2.05, 1.5, 1.0, "projector g\n256-512-128", "model", fs=7.8)
    box(ax, 7.0, 0.35, 1.5, 1.0, "projector g\n256-512-128", "model", fs=7.8)
    box(ax, 9.0, 1.05, 1.9, 1.3, "NT-Xent loss\npull z1, z2 together;\npush away 2N-2\nother views", "osr", fs=7.6)
    arrow(ax, 1.7, 1.7, 2.2, 2.5)
    arrow(ax, 1.7, 1.7, 2.2, 0.9)
    for y in (2.55, 0.85):
        arrow(ax, 4.4, y, 4.9, y)
        arrow(ax, 6.6, y, 7.0, y)
    arrow(ax, 8.5, 2.55, 9.0, 1.9)
    arrow(ax, 8.5, 0.85, 9.0, 1.5)
    ax.text(5.75, 1.7, "h = f(x) is kept\nfor downstream use", ha="center", va="center", fontsize=7.5, color=INK2)
    save_fig(fig, "method_simclr")


if __name__ == "__main__":
    pipeline()
    cnn_architecture()
    simclr_diagram()
    print("diagrams done")
