"""Publication-quality plotting helpers with one consistent visual system.

Colour rules (validated reference palette):
* categorical identity -> fixed slot order below, never cycled; scatter plots use <= 3 slots;
* magnitude (heatmaps, density maps, confusion matrices) -> single-hue blue ramp;
* text always uses ink colours, never series colours; recessive grid; one y-axis per chart.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from utils import FIG_DIR  # noqa: E402

# ---------------------------------------------------------------- palette
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = PALETTE
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#ffffff", "#f0efec"
SEQ_STEPS = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_STEPS)
DIV_CMAP = LinearSegmentedColormap.from_list("div_br", ["#184f95", "#6da7ec", NEUTRAL, "#ee8a89", "#b32d2d"])
# wafer maps: background, passing die, failing die
WAFER_CMAP = ListedColormap(["#ffffff", "#dcdbd5", "#1c5cab"])


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.labelsize": 9.5,
        "axes.edgecolor": BASELINE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "text.color": INK, "mathtext.fontset": "dejavusans",
    })


setup_style()


def save_fig(fig, name: str, folder: Path | None = None):
    folder = Path(folder) if folder else FIG_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- wafer maps
def tensor_to_rgb(x: np.ndarray) -> np.ndarray:
    """(2, S, S) coverage tensor -> RGB image using the same colours as raw wafer maps:
    background white, passing-die area light grey, failing-die coverage blended to blue."""
    x = x.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    m, f = np.clip(x[0], 0, 1), np.clip(x[1], 0, 1)
    white = np.array([1.0, 1.0, 1.0])
    grey = np.array([0xdc, 0xdb, 0xd5]) / 255.0
    blue = np.array([0x1c, 0x5c, 0xab]) / 255.0
    base = white[None, None] * (1 - m)[..., None] + grey[None, None] * m[..., None]
    a = np.clip(f, 0, 1)[..., None]
    return np.clip(base * (1 - a) + blue[None, None] * a, 0.0, 1.0)


def plot_tensor(ax, x: np.ndarray, title: str | None = None, fontsize: float = 8):
    ax.imshow(tensor_to_rgb(x), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fontsize, color=INK2, fontweight="normal", pad=2)


def plot_wafer(ax, wm: np.ndarray, title: str | None = None, fontsize: float = 8):
    """Plot a raw {0,1,2} wafer map (original die grid, aspect corrected to a circle)."""
    ax.imshow(wm, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest",
              aspect=wm.shape[1] / wm.shape[0] if wm.ndim == 2 else "equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fontsize, color=INK2, fontweight="normal", pad=2)


def plot_coverage(ax, x: np.ndarray, channel: int = 1, title: str | None = None, vmax: float = 1.0):
    x = x.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    ax.imshow(x[channel], cmap=SEQ_CMAP, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, color=INK2, fontweight="normal", pad=2)


# ---------------------------------------------------------------- generic charts
def hbar(ax, labels, values, color=BLUE, fmt="{:,.0f}", log=False, xlabel=None, label_pad=0.01):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.72, edgecolor=SURFACE, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
    vmax = max(values)
    for yi, v in zip(y, values):
        xpos = v * (1.15 if log else 1) + (0 if log else vmax * label_pad)
        ax.text(xpos, yi, fmt.format(v), va="center", ha="left", fontsize=8, color=INK2)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_confusion(ax, cm: np.ndarray, labels, normalize: bool = True, title: str | None = None,
                   fontsize: float = 7.5, cbar: bool = False):
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    im = ax.imshow(cmn, cmap=SEQ_CMAP, vmin=0, vmax=1 if normalize else cmn.max())
    n = len(labels)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(n):
        for j in range(n):
            v = cmn[i, j]
            if normalize and cm[i].sum() == 0:
                continue
            txt = f"{v:.2f}" if normalize else f"{int(v)}"
            if normalize and v < 0.005:
                txt = "0"
            ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize,
                    color="#ffffff" if v > 0.55 * (1 if normalize else cmn.max()) else INK2)
    if title:
        ax.set_title(title)
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im


def plot_curves(ax, x, series: dict, ylabel: str, title: str | None = None, colors=None):
    colors = colors or PALETTE
    for k, (name, y) in enumerate(series.items()):
        ax.plot(x[:len(y)], y, color=colors[k % len(colors)], label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if len(series) > 1:
        ax.legend()
