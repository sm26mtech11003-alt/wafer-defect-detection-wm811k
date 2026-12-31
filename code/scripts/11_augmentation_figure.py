"""Figure: label-preserving augmentations used for supervised training and SimCLR (CPU only).

    python scripts/11_augmentation_figure.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from augmentation import die_noise, random_flip, random_rotate, simclr_augment  # noqa: E402
from utils import DATA_PROCESSED, DISPLAY, SPLITS_DIR  # noqa: E402
from visualization import INK2, plot_tensor, save_fig  # noqa: E402


def main():
    torch.manual_seed(3)
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    picks = []
    for c in ("Edge-Loc", "Center", "Loc"):
        r = sp[(sp.split == "train") & (sp.failureType == c) & (sp.n_fail > 60)]["row"].values
        picks.append((c, int(np.random.default_rng(7).choice(r))))
    cols = ["original", "rotation 37°", "rotation 90° + flip", "die noise", "SimCLR view 1", "SimCLR view 2",
            "translation (NOT used)"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(1.55 * len(cols), 1.75 * len(picks)))
    for i, (c, r) in enumerate(picks):
        x = torch.tensor(np.asarray(X[r]), dtype=torch.float32)[None] / 255.0
        ang = torch.tensor([np.deg2rad(37.0)], dtype=torch.float32)
        cos, sin = torch.cos(ang), torch.sin(ang)
        theta = torch.stack([torch.stack([cos, -sin, torch.zeros(1)], 1), torch.stack([sin, cos, torch.zeros(1)], 1)], 1)
        grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
        rot37 = torch.nn.functional.grid_sample(x, grid, mode="bilinear", align_corners=False)
        r90 = torch.flip(torch.rot90(x, 1, dims=(2, 3)), dims=(3,))
        noisy = die_noise(x, p_add=(0.02, 0.02), p_drop=(0.3, 0.3))
        v1, v2 = simclr_augment(x), simclr_augment(x)
        shifted = torch.roll(x, shifts=(14, -12), dims=(2, 3))
        for j, im in enumerate([x, rot37, r90, noisy, v1, v2, shifted]):
            plot_tensor(axes[i, j], im[0].numpy(), cols[j] if i == 0 else None, fontsize=7.5)
        axes[i, 0].set_ylabel(DISPLAY[c], fontsize=8.5, color=INK2)
    fig.suptitle("Augmentations: rotations, reflections and mild die noise preserve the class; translation does not "
                 "(a shifted Center/Edge-Loc wafer changes its meaning)", fontsize=9.5)
    fig.tight_layout()
    save_fig(fig, "preproc_augmentation_examples")
    print("ok")


if __name__ == "__main__":
    main()
