"""Exploratory data analysis of WM-811K -> figures/eda_*.png and results/eda/*.

    python scripts/03_eda.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from data_loader import RawWaferStore, load_metadata  # noqa: E402
from preprocessing import feature_names, wafer_to_channels  # noqa: E402
from utils import (CLASSES_ALL, DATA_PROCESSED, DISPLAY, GLOBAL_SEED, RESULTS_DIR, SPLITS_DIR,  # noqa: E402
                   save_json)
from visualization import (AQUA, BLUE, GRID, INK2, MUTED, ORANGE, SEQ_CMAP, hbar, plot_coverage,  # noqa: E402
                           plot_wafer, save_fig)

OUT = RESULTS_DIR / "eda"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    rng = np.random.default_rng(GLOBAL_SEED)
    meta = load_metadata()
    store = RawWaferStore()
    lab = meta[meta["labelled"]]
    unl = meta[~meta["labelled"]]
    summary = {"n_wafers": len(meta), "n_labelled": len(lab), "n_unlabelled": len(unl),
               "pct_labelled": 100 * len(lab) / len(meta), "n_lots": int(meta["lotName"].nunique()),
               "n_corrupt": int(meta["corrupt"].sum()), "n_distinct_dims": int(meta.groupby(["height", "width"]).ngroups),
               "height_range": [int(meta.height.min()), int(meta.height.max())],
               "width_range": [int(meta.width.min()), int(meta.width.max())],
               "n_dies_stats": meta["n_dies"].describe().round(1).to_dict(),
               "missing_values_per_column": {c: int(meta[c].isna().sum()) for c in
                                             ["lotName", "waferIndex", "dieSize", "failureType", "trianTestLabel"]}}

    # ---------------- class distribution ----------------
    cc = lab["failureType"].value_counts().reindex(CLASSES_ALL)
    defects = cc.drop("none")
    tab = pd.DataFrame({"class": [DISPLAY[c] for c in CLASSES_ALL], "count": cc.values,
                        "pct_of_labelled": 100 * cc.values / cc.sum(),
                        "pct_of_defective": [np.nan] + list(100 * defects.values / defects.sum())})
    orig = pd.crosstab(lab["failureType"], lab["trianTestLabel"]).reindex(CLASSES_ALL)
    tab["orig_Training"] = orig["Training"].values
    tab["orig_Test"] = orig["Test"].values
    tab.to_csv(OUT / "eda_class_counts.csv", index=False)
    summary["imbalance_ratio_none_to_nearfull"] = float(cc["none"] / cc["Near-full"])
    summary["imbalance_ratio_largest_to_smallest_defect"] = float(defects.max() / defects.min())

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 2.2]})
    hbar(axes[0], ["Unlabelled", "Labelled"], [len(unl), len(lab)], color=BLUE, xlabel="Wafer maps")
    axes[0].set_title("(a) Labelled vs unlabelled")
    axes[0].set_xlim(0, len(unl) * 1.3)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    order = cc.sort_values(ascending=False)
    hbar(axes[1], [DISPLAY[c] for c in order.index], order.values, color=BLUE, log=True,
         xlabel="Wafer maps (log scale)")
    axes[1].set_title("(b) Labelled wafers per failure type")
    axes[1].set_xlim(50, order.max() * 6)
    save_fig(fig, "eda_class_distribution")

    # ---------------- representative examples ----------------
    n_ex = 7
    fig, axes = plt.subplots(len(CLASSES_ALL), n_ex, figsize=(n_ex * 1.05, len(CLASSES_ALL) * 1.12))
    for r, c in enumerate(CLASSES_ALL):
        ids = rng.choice(lab.index[lab["failureType"] == c].values, n_ex, replace=False)
        for k, wid in enumerate(ids):
            ax = axes[r, k]
            plot_wafer(ax, store.get(int(wid)))
            if k == 0:
                ax.set_ylabel(DISPLAY[c], rotation=0, ha="right", va="center", fontsize=9, color=INK2)
    fig.suptitle("Representative wafer maps per class (grey = passing die, blue = failing die)", fontsize=10,
                 y=0.995)
    fig.subplots_adjust(wspace=0.05, hspace=0.12, top=0.965)
    save_fig(fig, "eda_examples_per_class")

    # ---------------- dimensions ----------------
    dims = meta.groupby(["height", "width"]).size().sort_values(ascending=False)
    dims.head(25).rename("count").reset_index().to_csv(OUT / "eda_top_dimensions.csv", index=False)
    summary["top10_dims_share_pct"] = float(100 * dims.head(10).sum() / len(meta))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].hist(np.log10(meta["n_dies"].clip(lower=1)), bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel(r"$\log_{10}$(dies per wafer)")
    axes[0].set_ylabel("Wafer maps")
    axes[0].set_title("(a) Dies per wafer")
    agg = meta.groupby(["height", "width"]).size().reset_index(name="n")
    axes[1].scatter(agg["width"], agg["height"], s=4 + 60 * np.sqrt(agg["n"] / agg["n"].max()), color=BLUE,
                    alpha=0.55, linewidths=0)
    axes[1].set_xlabel("Map width (dies)")
    axes[1].set_ylabel("Map height (dies)")
    axes[1].set_title(f"(b) {len(agg)} distinct map sizes (area ~ frequency)")
    top = dims.head(12)
    hbar(axes[2], [f"{h}x{w}" for h, w in top.index], top.values, color=BLUE, xlabel="Wafer maps")
    axes[2].set_title("(c) Most frequent map sizes")
    axes[2].set_xlim(0, top.max() * 1.25)
    fig.tight_layout()
    save_fig(fig, "eda_dimensions")

    # dieSize vs counted dies
    summary["dieSize_equals_n_dies_pct"] = float(100 * np.mean(np.isclose(meta["dieSize"], meta["n_dies"])))
    summary["corr_dieSize_n_dies"] = float(np.corrcoef(meta["dieSize"], meta["n_dies"])[0, 1])

    # ---------------- failing-die ratio ----------------
    fr = [lab.loc[lab["failureType"] == c, "fail_ratio"].values for c in CLASSES_ALL]
    pd.DataFrame({DISPLAY[c]: pd.Series(v).describe() for c, v in zip(CLASSES_ALL, fr)}).T.round(4).to_csv(
        OUT / "eda_fail_ratio_by_class.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    bp = axes[0].boxplot(fr, orientation="vertical", patch_artist=True, widths=0.6, showfliers=False,
                         medianprops=dict(color="#0d366b", linewidth=1.4), whiskerprops=dict(color=MUTED),
                         capprops=dict(color=MUTED), boxprops=dict(edgecolor=BLUE, linewidth=0.8))
    for b in bp["boxes"]:
        b.set_facecolor("#cde2fb")
    axes[0].set_xticks(range(1, len(CLASSES_ALL) + 1))
    axes[0].set_xticklabels([DISPLAY[c] for c in CLASSES_ALL], rotation=30, ha="right")
    axes[0].set_ylabel("Failing-die ratio")
    axes[0].set_title("(a) Failing-die ratio by class (whiskers 1.5 IQR, outliers hidden)")
    bins = np.linspace(0, 1, 51)
    sample_unl = unl["fail_ratio"].sample(200_000, random_state=GLOBAL_SEED).values
    axes[1].hist(lab.loc[lab["failureType"] == "none", "fail_ratio"], bins=bins, density=True, histtype="step",
                 color=BLUE, linewidth=1.5, label="Labelled: Normal")
    axes[1].hist(lab.loc[lab["failureType"] != "none", "fail_ratio"], bins=bins, density=True, histtype="step",
                 color=ORANGE, linewidth=1.5, label="Labelled: defective")
    axes[1].hist(sample_unl, bins=bins, density=True, histtype="step", color=AQUA, linewidth=1.5,
                 label="Unlabelled (200k sample)")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Failing-die ratio")
    axes[1].set_ylabel("Density (log)")
    axes[1].set_title("(b) Labelled vs unlabelled")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save_fig(fig, "eda_fail_ratio")
    summary["fail_ratio_median"] = {"labelled_none": float(lab.loc[lab.failureType == "none", "fail_ratio"].median()),
                                    "labelled_defect": float(lab.loc[lab.failureType != "none", "fail_ratio"].median()),
                                    "unlabelled": float(unl["fail_ratio"].median())}

    # ---------------- spatial signature: mean failure-coverage map per class ----------------
    split = pd.read_csv(SPLITS_DIR / "labelled_split.csv", usecols=["row", "failureType"])
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    means, frac = {}, {}
    for c in CLASSES_ALL:
        rows = split.loc[split["failureType"] == c, "row"].values
        if len(rows) > 6000:
            rows = np.sort(rng.choice(rows, 6000, replace=False))
        x = np.asarray(X[rows], dtype=np.float32) / 255.0
        means[c] = x.mean(axis=0)
    fig, axes = plt.subplots(1, len(CLASSES_ALL), figsize=(len(CLASSES_ALL) * 1.45, 1.9))
    for ax, c in zip(axes, CLASSES_ALL):
        plot_coverage(ax, means[c], channel=1, title=DISPLAY[c], vmax=max(0.05, float(means[c][1].max())))
    fig.suptitle("Mean failing-die coverage per class (64x64 representation; each panel has its own scale)",
                 fontsize=9.5, y=1.04)
    save_fig(fig, "eda_mean_failure_maps")

    # ---------------- radial profiles (from handcrafted features) ----------------
    F = np.load(DATA_PROCESSED / "features_handcrafted.npy", mmap_mode="r")
    names = feature_names()
    ridx = [names.index(f"radial_{k}") for k in range(10)]
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv", usecols=["row", "failureType"])
    rcent = (np.arange(10) + 0.5) / 10
    fig, axes = plt.subplots(2, 5, figsize=(12, 4.6), sharex=True)
    base = np.asarray(F[sp.loc[sp.failureType == "none", "row"].values][:, ridx]).mean(axis=0)
    prof_tab = {}
    for ax, c in zip(axes.ravel(), CLASSES_ALL + [None]):
        if c is None:
            ax.axis("off")
            continue
        P = np.asarray(F[sp.loc[sp.failureType == c, "row"].values][:, ridx])
        q25, q50, q75 = np.percentile(P, [25, 50, 75], axis=0)
        prof_tab[DISPLAY[c]] = P.mean(axis=0)
        ax.fill_between(rcent, q25, q75, color="#cde2fb", linewidth=0)
        ax.plot(rcent, P.mean(axis=0), color=BLUE, label="class mean")
        ax.plot(rcent, base, color=MUTED, linewidth=1.0, linestyle="--", label="Normal mean")
        ax.set_title(DISPLAY[c])
        ax.set_ylim(0, 1)
    axes[0, 0].legend(loc="upper left", fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Normalised radius r")
    for ax in axes[:, 0]:
        ax.set_ylabel("Failing-die density")
    fig.suptitle("Radial failure-density profiles (line = mean, band = inter-quartile range)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "eda_radial_profiles")
    pd.DataFrame(prof_tab, index=[f"r={v:.2f}" for v in rcent]).T.round(4).to_csv(OUT / "eda_radial_profiles.csv")

    # ---------------- lots, wafer index and duplicates ----------------
    g = meta.groupby("lotName").agg(n=("wafer_id", "size"), nlab=("labelled", "sum"))
    summary["lots"] = {"n_lots": len(g), "fully_labelled": int((g.nlab == g.n).sum()),
                       "partially_labelled": int(((g.nlab > 0) & (g.nlab < g.n)).sum()),
                       "unlabelled_only": int((g.nlab == 0).sum()), "wafers_per_lot_median": float(g.n.median())}
    lp = lab.groupby("lotName")["failureType"].nunique()
    summary["labelled_lots_with_multiple_failure_types"] = int((lp > 1).sum())
    ct = pd.crosstab(lab["waferIndex"], lab["failureType"] != "none")
    chi2, p, dof, _ = stats.chi2_contingency(ct.values)
    summary["waferIndex_vs_defective_chi2"] = {"chi2": float(chi2), "p": float(p), "dof": int(dof)}
    rate = (ct[True] / ct.sum(axis=1)).values
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.bar(ct.index.values, 100 * rate, color=BLUE, width=0.75, edgecolor="white")
    ax.set_xlabel("Wafer index within lot (slot 1-25)")
    ax.set_ylabel("Defective share of\nlabelled wafers (%)")
    ax.set_title(f"Defect rate by wafer slot ($\\chi^2$={chi2:.0f}, dof={dof}, p={p:.1e})")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "eda_defect_rate_by_slot")

    dup = meta[meta["map_hash"].duplicated(keep=False)]
    dg = dup.groupby("map_hash").agg(n=("wafer_id", "size"), nlot=("lotName", "nunique"),
                                     nlab=("labelled", "sum"), nf=("n_fail", "first"))
    summary["duplicates"] = {"n_dup_groups": len(dg), "n_wafers_in_dup_groups": int(dg.n.sum()),
                             "pct_wafers_in_dup_groups": float(100 * dg.n.sum() / len(meta)),
                             "groups_spanning_multiple_lots": int((dg.nlot > 1).sum()),
                             "groups_with_lt10_failing_dies": int((dg.nf < 10).sum()),
                             "labelled_dup_groups": int((dg.nlab > 1).sum())}
    # original train/test split: does it contain cross-split identical maps?
    tr_h = set(lab.loc[lab.trianTestLabel == "Training", "map_hash"])
    te = lab[lab.trianTestLabel == "Test"]
    summary["original_split"] = {"n_training": int((lab.trianTestLabel == "Training").sum()),
                                 "n_test": len(te),
                                 "test_wafers_with_identical_map_in_training": int(te["map_hash"].isin(tr_h).sum()),
                                 "lots_in_both": int((lab.groupby("lotName")["trianTestLabel"].nunique() > 1).sum())}

    # ---------------- preprocessing illustration ----------------
    picks = []
    for target in (30, 60, 150):
        cand = lab[(lab["failureType"] != "none") & (lab["height"].between(target - 3, target + 3))]
        picks.append(int(cand.sample(1, random_state=GLOBAL_SEED).index[0]))
    fig, axes = plt.subplots(len(picks), 3, figsize=(6.4, 2.15 * len(picks)))
    for r, wid in enumerate(picks):
        wm = store.get(wid)
        x = wafer_to_channels(wm)
        plot_wafer(axes[r, 0], wm, f"raw {wm.shape[0]}x{wm.shape[1]} ({DISPLAY[lab.loc[wid, 'failureType']]})")
        plot_coverage(axes[r, 1], x, 0, "ch.0: wafer mask (64x64)")
        plot_coverage(axes[r, 2], x, 1, "ch.1: failing-die coverage (64x64)")
    fig.subplots_adjust(wspace=0.08, hspace=0.25)
    save_fig(fig, "preproc_representation")

    # split distribution figure
    ss = pd.read_csv(SPLITS_DIR / "labelled_split.csv", usecols=["failureType", "split"])
    ctab = pd.crosstab(ss["failureType"], ss["split"]).reindex(CLASSES_ALL)[["train", "val", "test"]]
    ctab.to_csv(OUT / "split_class_counts.csv")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    xb = np.arange(len(CLASSES_ALL))
    for k, (s, col) in enumerate(zip(["train", "val", "test"], [BLUE, ORANGE, AQUA])):
        ax.bar(xb + (k - 1) * 0.27, ctab[s].values, width=0.25, color=col, label=s.capitalize(), edgecolor="white",
               linewidth=0.6)
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([DISPLAY[c] for c in CLASSES_ALL])
    ax.set_ylabel("Wafer maps (log)")
    ax.set_title("Lot-grouped, duplicate-aware stratified split (60/20/20)")
    ax.legend(ncol=3, loc="upper right")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "preproc_split_distribution")

    save_json(summary, OUT / "eda_summary.json")
    print("EDA done")


if __name__ == "__main__":
    main()
