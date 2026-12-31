"""GPU data augmentation for 2-channel wafer tensors (B, 2, S, S), values in [0, 1].

Which transformations are label preserving for wafer maps?
-----------------------------------------------------------
* Rotation (any angle) and reflection: YES.  A wafer is a disc and every WM-811K category is
  defined by *radial* position and shape (centre / ring / edge / local cluster / line / random),
  not by absolute orientation, so the D4 group and arbitrary in-plane rotations keep the label.
  (Orientation can matter for root-cause analysis, e.g. a notch-aligned scratch, but not for the
  class definition.)
* Translation and random cropping: NO.  "Center", "Loc" and "Edge-Loc" differ only in *where*
  the cluster sits relative to the wafer centre/edge.  Shifting or cropping can turn a Center
  defect into a Loc defect or cut off an Edge-Ring, so these (core SimCLR augmentations for
  natural images) are excluded.  Only a very mild isotropic shrink (scale 0.92-1.0, no shift)
  is used in self-supervised pre-training.
* Colour/brightness jitter: NO.  Channel values are physical coverages (die present / failing).
* Die-level noise: MILD ONLY.  Sparse spurious failures (salt, <=2 % of the wafer) and random
  removal of failing dies (<=30 %) mimic test noise and pattern thinning without changing the
  dominant spatial signature; heavier noise would turn any wafer into "Random".
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _uniform(b, lo, hi, device):
    return torch.empty(b, device=device).uniform_(lo, hi)


def random_flip(x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    flip = torch.rand(x.shape[0], device=x.device) < p
    if flip.any():
        x = x.clone()
        x[flip] = torch.flip(x[flip], dims=(3,))
    return x


def random_rotate(x: torch.Tensor, max_deg: float = 180.0, scale=(1.0, 1.0)) -> torch.Tensor:
    """Per-sample rotation by U(-max_deg, max_deg) (+ optional isotropic scale), bilinear."""
    b = x.shape[0]
    ang = _uniform(b, -math.radians(max_deg), math.radians(max_deg), x.device)
    s = _uniform(b, scale[0], scale[1], x.device)
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def die_noise(x: torch.Tensor, p_add=(0.0, 0.02), p_drop=(0.0, 0.3), cell: int = 2) -> torch.Tensor:
    """Sparse spurious failures inside the wafer + random removal of failing coverage.
    Noise is drawn on a (S/cell)^2 grid so that it resembles die-sized events."""
    b, _, s, _ = x.shape
    m, f = x[:, :1], x[:, 1:2]
    g = s // cell
    pa = _uniform(b, *p_add, x.device).view(b, 1, 1, 1)
    pdr = _uniform(b, *p_drop, x.device).view(b, 1, 1, 1)
    add = (torch.rand(b, 1, g, g, device=x.device) < pa).float()
    drop = (torch.rand(b, 1, g, g, device=x.device) < pdr).float()
    add = F.interpolate(add, scale_factor=cell, mode="nearest")
    drop = F.interpolate(drop, scale_factor=cell, mode="nearest")
    f2 = torch.maximum(f * (1 - drop), add * (m > 0.5).float() * m)
    f2 = torch.minimum(f2, m)
    return torch.cat([m, f2], 1)


def random_d4(x: torch.Tensor) -> torch.Tensor:
    """Random element of the dihedral group D4 (rotations by multiples of 90 deg + reflection).
    Exact on the pixel grid: no interpolation blur, so train and test inputs stay identically sharp."""
    k = torch.randint(0, 4, (x.shape[0],), device=x.device)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return random_flip(out)


def supervised_augment(x: torch.Tensor, mode: str = "rot") -> torch.Tensor:
    """Label-preserving augmentation for supervised training.
    rot   : arbitrary rotation (bilinear) + reflection
    d4    : exact D4 group transformation
    d4rot : D4 for every sample + arbitrary rotation for a random half of the batch"""
    if mode == "rot":
        return random_flip(random_rotate(x, 180.0))
    if mode == "d4":
        return random_d4(x)
    if mode == "d4rot":
        x = random_d4(x)
        m = torch.rand(x.shape[0], device=x.device) < 0.5
        if m.any():
            x = x.clone()
            x[m] = random_rotate(x[m], 180.0)
        return x
    raise ValueError(mode)


def simclr_augment(x: torch.Tensor) -> torch.Tensor:
    """One stochastic view for contrastive pre-training (no translation / cropping)."""
    x = random_flip(random_rotate(x, 180.0, scale=(0.92, 1.0)))
    return die_noise(x)


def to_float(xb_uint8: torch.Tensor) -> torch.Tensor:
    return xb_uint8.float().div_(255.0)
