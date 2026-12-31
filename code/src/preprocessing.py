"""Preprocessing: fixed-size 2-channel representation, handcrafted features, leakage-safe splits.

Representation
--------------
A raw wafer map W in {0,1,2}^{H x W} (0 = no die / background, 1 = passing die, 2 = failing die)
is converted to two channels on a common S x S grid (S = 64):

    channel 0 (wafer mask)  M = A_H (1[W > 0]) A_W^T
    channel 1 (fail map)    F = A_H (1[W = 2]) A_W^T

A_n is the S x n *area-resampling* matrix whose entry (i, j) is the fraction of output cell i
covered by input cell j.  Unlike nearest-neighbour resizing (common in the literature) this is
exact box-filter resampling: no failing die can be dropped when down-sampling (each output pixel
holds the fraction of its area that is covered by failing dies), and up-sampling is exact
replication with fractional boundaries.  Stretching the die grid to a square restores the
(physically circular) wafer outline because die aspect ratios make H/W != 1.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from utils import CLASSES_ALL, IMG_SIZE

# --------------------------------------------------------------------------------------
# Area resampling
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def area_matrix(n_in: int, n_out: int) -> np.ndarray:
    """(n_out x n_in) box-filter resampling matrix; each row sums to 1."""
    R = np.zeros((n_out, n_in), np.float32)
    scale = n_in / n_out
    for i in range(n_out):
        start, end = i * scale, (i + 1) * scale
        j0, j1 = int(np.floor(start)), int(np.ceil(end - 1e-9))
        for j in range(j0, min(j1, n_in)):
            ov = min(end, j + 1) - max(start, j)
            if ov > 0:
                R[i, j] = ov
        R[i] /= R[i].sum()
    return R


def wafer_to_channels(wm: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Raw map (H, W) -> float32 (2, size, size) with values in [0, 1]."""
    H, W = wm.shape
    Rh, Rw = area_matrix(H, size), area_matrix(W, size)
    mask = (wm > 0).astype(np.float32)
    fail = (wm == 2).astype(np.float32)
    return np.stack([Rh @ mask @ Rw.T, Rh @ fail @ Rw.T])


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def build_tensor_array(store, wafer_ids, size: int = IMG_SIZE, out=None) -> np.ndarray:
    """Convert a list of wafers to a uint8 array (N, 2, size, size) (value/255 = coverage)."""
    n = len(wafer_ids)
    if out is None:
        out = np.empty((n, 2, size, size), np.uint8)
    for k, wid in enumerate(wafer_ids):
        out[k] = to_uint8(wafer_to_channels(store.get(int(wid)), size))
    return out


def downsample2(x: np.ndarray) -> np.ndarray:
    """2x2 average pooling of (N, C, S, S) arrays (e.g. 64 -> 32)."""
    N, C, S, _ = x.shape
    return x.reshape(N, C, S // 2, 2, S // 2, 2).mean(axis=(3, 5))


# --------------------------------------------------------------------------------------
# Handcrafted features (computed on the ORIGINAL die grid)
# --------------------------------------------------------------------------------------
N_RADIAL, N_SECTOR, N_RADON_T, RADON_ANGLES = 10, 8, 20, np.deg2rad(np.arange(0, 180, 5))


def feature_names() -> list[str]:
    names = ["fail_ratio", "log_n_dies"]
    names += [f"radial_{k}" for k in range(N_RADIAL)]
    names += [f"sector_sorted_{k}" for k in range(N_SECTOR)]
    names += [f"outer_sector_sorted_{k}" for k in range(N_SECTOR)]
    names += ["wu_top", "wu_right", "wu_bottom", "wu_left"] + [f"wu_inner_{i}{j}" for i in range(3) for j in range(3)]
    names += [f"radon_mean_{k}" for k in range(N_RADON_T)] + [f"radon_std_{k}" for k in range(N_RADON_T)]
    names += ["geo_area", "geo_perimeter_ratio", "geo_major", "geo_minor", "geo_eccentricity",
              "geo_solidity", "geo_centroid_r", "geo_log_ncomp", "geo_largest_frac"]
    return names


def handcrafted_features(wm: np.ndarray) -> np.ndarray:
    """90-D descriptor: density, radial/angular profiles, Wu et al. (2015) regional densities,
    projection (Radon) profiles and geometry of the most salient failing-die cluster."""
    from scipy import ndimage
    from skimage.measure import regionprops

    H, W = wm.shape
    die = wm > 0
    fail = wm == 2
    n_d = max(int(die.sum()), 1)
    n_f = int(fail.sum())
    yy, xx = np.mgrid[0:H, 0:W]
    ys, xs = np.nonzero(die)
    if len(ys) == 0:
        return np.zeros(len(feature_names()), np.float32)
    cy, cx = (ys.min() + ys.max()) / 2.0, (xs.min() + xs.max()) / 2.0
    ry = (ys.max() - ys.min()) / 2.0 + 0.5
    rx = (xs.max() - xs.min()) / 2.0 + 0.5
    ny, nx = (yy - cy) / ry, (xx - cx) / rx  # wafer -> approx unit disc
    r = np.sqrt(ny ** 2 + nx ** 2)
    th = np.arctan2(ny, nx)

    feats = [n_f / n_d, np.log(n_d)]
    # radial profile
    rb = np.minimum((r * N_RADIAL).astype(int), N_RADIAL - 1)
    cd = np.bincount(rb[die], minlength=N_RADIAL)
    cf = np.bincount(rb[fail], minlength=N_RADIAL)
    feats += list(cf / np.maximum(cd, 1))
    # angular sectors (sorted -> rotation invariant)
    sb = (((th + np.pi) / (2 * np.pi)) * N_SECTOR).astype(int) % N_SECTOR
    for region in (die, die & (r >= 0.7)):
        sd = np.bincount(sb[region], minlength=N_SECTOR)
        sf = np.bincount(sb[region & fail], minlength=N_SECTOR)
        feats += list(np.sort(sf / np.maximum(sd, 1))[::-1])
    # Wu et al. 13 regional densities: 4 edge strips + 3x3 inner grid
    rb5 = np.linspace(0, H, 6).round().astype(int)
    cb5 = np.linspace(0, W, 6).round().astype(int)

    def dens(sl):
        d = die[sl].sum()
        return fail[sl].sum() / d if d > 0 else 0.0
    feats += [dens(np.s_[:rb5[1], :]), dens(np.s_[:, cb5[4]:]), dens(np.s_[rb5[4]:, :]), dens(np.s_[:, :cb5[1]])]
    for i in range(1, 4):
        for j in range(1, 4):
            feats.append(dens(np.s_[rb5[i]:rb5[i + 1], cb5[j]:cb5[j + 1]]))
    # projection (Radon) profiles of the fail-fraction along parallel lines
    py, px = ny[die], nx[die]
    pf = fail[die].astype(np.float64)
    nb = 2 * N_RADON_T
    prof = np.zeros((len(RADON_ANGLES), nb))
    for a, ang in enumerate(RADON_ANGLES):
        t = px * np.cos(ang) + py * np.sin(ang)
        tb = np.clip(((t + 1.0) / 2.0 * nb).astype(int), 0, nb - 1)
        dd = np.bincount(tb, minlength=nb)
        ff = np.bincount(tb, weights=pf, minlength=nb)
        prof[a] = ff / np.maximum(dd, 1)
    mean_t = prof.mean(axis=0).reshape(N_RADON_T, 2).mean(axis=1)
    std_t = prof.std(axis=0).reshape(N_RADON_T, 2).mean(axis=1)
    feats += list(mean_t) + list(std_t)
    # geometry of the largest 8-connected failing cluster
    if n_f > 0:
        lab, ncomp = ndimage.label(fail, structure=np.ones((3, 3), int))
        sizes = np.bincount(lab.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        rp = regionprops((lab == big).astype(np.uint8))[0]
        diam = 2.0 * np.sqrt(n_d / np.pi)
        area = rp.area
        cyy, cxx = rp.centroid
        cr = np.sqrt(((cyy - cy) / ry) ** 2 + ((cxx - cx) / rx) ** 2)
        feats += [area / n_d, rp.perimeter / (2 * np.sqrt(np.pi * area)), rp.major_axis_length / diam,
                  rp.minor_axis_length / diam, rp.eccentricity, rp.solidity, cr, np.log1p(ncomp), area / n_f]
    else:
        feats += [0.0] * 9
    return np.asarray(feats, np.float32)


def _feature_chunk(ids, archive, index):
    from data_loader import RawWaferStore
    store = RawWaferStore(archive, index)
    return np.stack([handcrafted_features(store.get(int(i))) for i in ids])


def compute_features_parallel(wafer_ids, archive, index, n_jobs: int = 8, chunk: int = 2000):
    from joblib import Parallel, delayed
    chunks = [wafer_ids[i:i + chunk] for i in range(0, len(wafer_ids), chunk)]
    parts = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_feature_chunk)(c, archive, index) for c in chunks)
    return np.concatenate(parts)


# --------------------------------------------------------------------------------------
# Leakage-safe grouping and splitting
# --------------------------------------------------------------------------------------
def lot_components(meta: pd.DataFrame, min_fail: int = 10) -> np.ndarray:
    """Union-find over lots: two lots are linked if they contain an identical wafer map with
    at least ``min_fail`` failing dies (such coincidences are practically impossible for
    different physical wafers, so they indicate duplicated records).  Returns a component id
    per wafer (row of ``meta``)."""
    lots = meta["lotName"].astype(str).values
    uniq, inv = np.unique(lots, return_inverse=True)
    parent = np.arange(len(uniq))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    dup = meta[meta["map_hash"].duplicated(keep=False) & (meta["n_fail"] >= min_fail)]
    for _, idx in dup.groupby("map_hash").indices.items():
        ls = np.unique(inv[dup.index.values[idx]])
        r0 = find(ls[0])
        for l in ls[1:]:
            rr = find(l)
            if rr != r0:
                parent[rr] = r0
    roots = np.array([find(i) for i in range(len(uniq))])
    return roots[inv]


def dedupe_labelled(lab: pd.DataFrame):
    """Remove label-conflicting duplicate groups entirely, then keep one copy per identical map."""
    nlab = lab.groupby("map_hash")["failureType"].transform("nunique")
    conflicting = lab[nlab > 1]
    clean = lab[nlab == 1]
    redundant = clean[clean["map_hash"].duplicated(keep="first")]
    kept = clean[~clean["map_hash"].duplicated(keep="first")]
    return kept, {"n_conflicting_wafers": int(len(conflicting)),
                  "n_conflicting_groups": int(conflicting["map_hash"].nunique()),
                  "n_redundant_copies_removed": int(len(redundant))}


def stratified_group_split(lab: pd.DataFrame, n_folds: int = 5, seeds=range(30), test_fold: int = 0,
                           val_fold: int = 1):
    """60/20/20 stratified group split.  The seed is chosen purely on class-proportion balance
    (no model is involved), minimising the squared relative deviation from the 20 % target."""
    from sklearn.model_selection import StratifiedGroupKFold
    y = lab["failureType"].astype(str).values
    groups = lab["component"].values
    target = 1.0 / n_folds
    best = None
    for seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold = np.empty(len(lab), int)
        for k, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            fold[te] = k
        dev = 0.0
        for c in CLASSES_ALL:
            mc = y == c
            for k in (test_fold, val_fold):
                dev += ((np.mean(fold[mc] == k) - target) / target) ** 2
        if best is None or dev < best[0]:
            best = (dev, seed, fold.copy())
    dev, seed, fold = best
    split = np.where(fold == test_fold, "test", np.where(fold == val_fold, "val", "train"))
    return split, {"chosen_seed": int(seed), "balance_objective": float(dev), "n_seeds_tried": len(list(seeds))}
