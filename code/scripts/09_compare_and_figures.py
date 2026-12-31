"""Comparison tables and publication figures from the saved experiment outputs.

Every block is independent and skipped when its inputs do not exist yet, so the script can be
re-run at any time:      python scripts/09_compare_and_figures.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import roc_points  # noqa: E402
from models import CONVENTIONAL_NAMES  # noqa: E402
from utils import (CLASSES_ALL, CM_DIR, DATA_PROCESSED, DISPLAY, EXP_RESULT_DIR, KNOWN_CLASSES, LOG_DIR,  # noqa: E402
                   METRIC_DIR, OSR_DIR, RESULTS_DIR, SPLITS_DIR, display_names, load_json)
from visualization import (AQUA, BLUE, GREEN, INK2, MAGENTA, MUTED, ORANGE, PALETTE, RED, SEQ_CMAP,  # noqa: E402
                           VIOLET, YELLOW, plot_confusion, plot_tensor, save_fig)

REP_NAME = {"hc": "handcrafted (90-D)", "pca": "PCA-64 of pixels", "pix": "raw pixels (1024-D)"}


def tags(pattern):
    return sorted(f.stem for f in METRIC_DIR.glob("*.json") if re.match(pattern, f.stem))


def agg_deep(pattern, name):
    ts = tags(pattern)
    if not ts:
        return None
    M = [load_json(METRIC_DIR / f"{t}.json") for t in ts]

    def ms(f):
        v = np.array([f(m) for m in M], float)
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
    r = {"model": name, "n_seeds": len(M)}
    for key, f in {"val_macro_f1": lambda m: m["val"]["macro_f1"], "test_macro_f1": lambda m: m["test"]["macro_f1"],
                   "test_accuracy": lambda m: m["test"]["accuracy"], "test_weighted_f1": lambda m: m["test"]["weighted_f1"],
                   "test_balanced_accuracy": lambda m: m["test"]["balanced_accuracy"],
                   "test_defect_macro_f1": lambda m: m["test"]["defect_macro_f1"]}.items():
        r[key], r[key + "_std"] = ms(f)
    if "train_seconds" in M[0]:
        r["fit_seconds"] = float(np.mean([m["train_seconds"] for m in M]))
        r["cpu_ms_per_wafer"] = float(np.mean([m["cpu_inference_ms_per_wafer"] for m in M]))
        r["gpu_ms_per_wafer"] = float(np.mean([m["gpu_inference_ms_per_wafer"] for m in M]))
        r["model_size_mb"] = float(np.mean([m["checkpoint_mb"] for m in M]))
        r["n_params"] = M[0]["n_params"]
    r["per_class_f1"] = {c: float(np.mean([m["test"]["per_class"][c]["f1"] for m in M])) for c in M[0]["test"]["per_class"]}
    r["tags"] = ",".join(ts)
    return r


# ======================================================================================
def closed_set_comparison():
    p = RESULTS_DIR / "conventional_closed9_summary.csv"
    if not p.exists():
        return
    conv = pd.read_csv(p)
    best = conv.sort_values("val_macro_f1", ascending=False).groupby("model").head(1)
    rows = []
    for _, r in best.iterrows():
        m = load_json(METRIC_DIR / f"conventional_closed9_{r['model']}_{r['representation']}.json")
        rows.append({"model": f"{CONVENTIONAL_NAMES[r['model']]} [{r['representation']}]", "family": "conventional",
                     "val_macro_f1": r["val_macro_f1"], "test_macro_f1": r["test_macro_f1"], "test_macro_f1_std": 0.0,
                     "test_accuracy": r["test_accuracy"], "test_weighted_f1": r["test_weighted_f1"],
                     "test_balanced_accuracy": r["test_balanced_accuracy"],
                     "test_defect_macro_f1": m["test"]["defect_macro_f1"], "fit_seconds": r["fit_seconds"],
                     "cpu_ms_per_wafer": r["inference_ms_per_wafer"], "model_size_mb": r["model_size_mb"], "n_seeds": 1,
                     "per_class_f1": {c: m["test"]["per_class"][c]["f1"] for c in CLASSES_ALL},
                     "best_config": r["best_config"]})
    for pat, name in ((r"^mlp_closed9_s\d+$", "MLP (PyTorch, pixels)"), (r"^cnn_closed9_s\d+$", "CNN (proposed)"),
                      (r"^cnn_closed9_s\d+_cap20k$", "CNN (same 20k-none subset)")):
        d = agg_deep(pat, name)
        if d:
            d["family"] = "deep"
            rows.append(d)
    df = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    pcf = pd.DataFrame([r["per_class_f1"] for r in df.to_dict("records")], index=df["model"]).rename(columns=DISPLAY)
    pcf.round(4).to_csv(RESULTS_DIR / "per_class_f1_closed9.csv")
    out = df.drop(columns=["per_class_f1"])
    out.round(5).to_csv(RESULTS_DIR / "performance_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(df) + 0.9))
    y = np.arange(len(df))
    cols = [BLUE if f == "deep" else "#86b6ef" for f in df["family"]]
    ax.barh(y, df["test_macro_f1"], xerr=df["test_macro_f1_std"].fillna(0), color=cols, height=0.7,
            error_kw=dict(ecolor=INK2, lw=0.9, capsize=2.5), edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"])
    ax.invert_yaxis()
    for yi, v, s in zip(y, df["test_macro_f1"], df["test_macro_f1_std"].fillna(0)):
        ax.text(v + s + 0.008, yi, f"{v:.3f}" + (f" ± {s:.3f}" if s > 0 else ""), va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Test macro-F1 (9 classes)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Closed-set classification: test macro-F1 (dark = deep, light = conventional)")
    save_fig(fig, "results_model_comparison_closed9")

    # per-class F1 heatmap
    fig, ax = plt.subplots(figsize=(9.2, 0.42 * len(pcf) + 1.4))
    im = ax.imshow(pcf.values, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(pcf.shape[1]))
    ax.set_xticklabels(pcf.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pcf)))
    ax.set_yticklabels(pcf.index)
    ax.grid(False)
    for i in range(pcf.shape[0]):
        for j in range(pcf.shape[1]):
            v = pcf.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else INK2)
    ax.set_title("Per-class test F1 (closed set, 9 classes)")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    save_fig(fig, "results_per_class_f1_closed9")

    # representation comparison (all conventional models x representations)
    piv = conv.pivot_table(index="model", columns="representation", values="test_macro_f1")
    piv = piv.reindex([m for m in ["knn", "svm", "dt", "rf", "hgb", "lr", "mlp"] if m in piv.index])
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    x = np.arange(len(piv))
    for k, (rep, col) in enumerate(zip(["hc", "pca", "pix"], [BLUE, ORANGE, AQUA])):
        if rep in piv:
            ax.bar(x + (k - 1) * 0.27, piv[rep].values, width=0.25, color=col, label=REP_NAME[rep], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([CONVENTIONAL_NAMES[m] for m in piv.index], rotation=15, ha="right")
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Conventional models: effect of the input representation (closed set)")
    save_fig(fig, "results_representation_comparison")

    # efficiency: CPU latency vs macro-F1
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.scatter(df["cpu_ms_per_wafer"], df["test_macro_f1"], s=36, color=BLUE, zorder=3)
    for _, r in df.iterrows():
        ax.annotate(r["model"].split(" [")[0], (r["cpu_ms_per_wafer"], r["test_macro_f1"]), fontsize=7.5,
                    color=INK2, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("CPU inference time per wafer (ms, log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Accuracy-latency trade-off (closed set)")
    save_fig(fig, "results_efficiency")

    # confusion matrices: best conventional vs CNN
    bc = df[df["family"] == "conventional"].iloc[0]
    key = best.sort_values("test_macro_f1", ascending=False).iloc[0]
    cm1 = pd.read_csv(CM_DIR / f"conventional_closed9_{key['model']}_{key['representation']}.csv", index_col=0).values
    cnn_t = tags(r"^cnn_closed9_s0$")
    if cnn_t:
        cm2 = pd.read_csv(CM_DIR / f"{cnn_t[0]}.csv", index_col=0).values
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
        plot_confusion(axes[0], cm1, display_names(CLASSES_ALL), title=f"(a) {bc['model']}")
        plot_confusion(axes[1], cm2, display_names(CLASSES_ALL), title="(b) CNN (seed 0)")
        fig.tight_layout()
        save_fig(fig, "results_confusion_closed9")


def known_class_open7_comparison():
    rows = []
    p = RESULTS_DIR / "conventional_open7_summary.csv"
    if p.exists():
        conv = pd.read_csv(p)
        best = conv.sort_values("val_macro_f1", ascending=False).groupby("model").head(1)
        for _, r in best.iterrows():
            rows.append({"model": f"{CONVENTIONAL_NAMES[r['model']]} [{r['representation']}]", "family": "conventional",
                         "val_macro_f1": r["val_macro_f1"], "test_macro_f1": r["test_macro_f1"],
                         "test_macro_f1_std": 0.0, "test_accuracy": r["test_accuracy"],
                         "test_weighted_f1": r["test_weighted_f1"], "n_seeds": 1})
    for pat, name in ((r"^mlp_open7_s\d+$", "MLP (PyTorch, pixels)"), (r"^cnn_open7_s\d+$", "CNN (scratch)"),
                      (r"^cnn_open7_s\d+_simclr_ft$", "CNN (SimCLR init, fine-tuned)"),
                      (r"^simclr_linear_open7_s\d+$", "SimCLR frozen + linear probe")):
        d = agg_deep(pat, name)
        if d:
            d["family"] = "deep"
            rows.append({k: d[k] for k in ("model", "family", "val_macro_f1", "test_macro_f1", "test_macro_f1_std",
                                            "test_accuracy", "test_weighted_f1", "n_seeds")})
    for t in tags(r"^cae_pool_open7_s\d+$"):
        m = load_json(METRIC_DIR / f"{t}.json")["linear_probe"]
        rows.append({"model": "CAE-pool frozen + linear probe", "family": "deep", "val_macro_f1": m["val"]["macro_f1"],
                     "test_macro_f1": m["test"]["macro_f1"], "test_macro_f1_std": 0.0,
                     "test_accuracy": m["test"]["accuracy"], "test_weighted_f1": m["test"]["weighted_f1"], "n_seeds": 1})
    if rows:
        pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False).round(5).to_csv(
            RESULTS_DIR / "known_class_comparison_open7.csv", index=False)


# ======================================================================================
def training_curves():
    specs = [("cnn_open7_s0", "CNN (open-set protocol, seed 0)"), ("cnn_closed9_s0", "CNN (closed set, seed 0)"),
             ("mlp_open7_s0", "MLP (open-set protocol, seed 0)"), ("cnn_open7_s0_simclr_ft", "CNN, SimCLR init (seed 0)")]
    specs = [s for s in specs if (LOG_DIR / f"{s[0]}_history.csv").exists()]
    if specs:
        fig, axes = plt.subplots(2, len(specs), figsize=(3.6 * len(specs), 5.4), squeeze=False)
        for j, (t, title) in enumerate(specs):
            h = pd.read_csv(LOG_DIR / f"{t}_history.csv")
            best = load_json(METRIC_DIR / f"{t}.json")["best_epoch"] if (METRIC_DIR / f"{t}.json").exists() else None
            ax = axes[0, j]
            ax.plot(h["epoch"], h["train_loss"], color=BLUE, label="train (CE, live weights)")
            ax.plot(h["epoch"], h["val_loss"], color=ORANGE, label="validation (CE, EMA weights)")
            ax.set_yscale("log")
            ax.set_title(title, fontsize=9.5)
            ax.set_ylabel("Loss (log scale)")
            ax.legend(fontsize=7)
            ax = axes[1, j]
            ax.plot(h["epoch"], h["train_acc"], color=BLUE, label="train accuracy")
            ax.plot(h["epoch"], h["val_acc"], color=ORANGE, label="val accuracy")
            ax.plot(h["epoch"], h["val_macro_f1"], color=AQUA, label="val macro-F1")
            if best:
                ax.axvline(best, color=MUTED, lw=0.9, ls="--")
                ax.text(best, 0.995, " selected epoch", color=MUTED, fontsize=7, va="top")
            ax.set_ylim(0.4, 1.0)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Score")
            ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        save_fig(fig, "results_training_curves")
    ae = [(t, n) for t, n in (("cae_known_open7_s0", "CAE trained on known classes"),
                              ("cae_pool_open7_s0", "CAE trained on unlabelled pool")) if (LOG_DIR / f"{t}_history.csv").exists()]
    simclr = LOG_DIR / "simclr_pretrain_history.csv"
    n = len(ae) + (2 if simclr.exists() else 0)
    if n:
        ncol = 2 if n == 4 else n
        fig, axs = plt.subplots((n + ncol - 1) // ncol, ncol, figsize=(4.6 * ncol, 3.0 * ((n + ncol - 1) // ncol)),
                                squeeze=False)
        axes = axs.reshape(1, -1)
        k = 0
        for t, title in ae:
            h = pd.read_csv(LOG_DIR / f"{t}_history.csv")
            ax = axes[0, k]
            ax.plot(h["epoch"], h["train_loss"], color=BLUE, label="train BCE")
            ax.plot(h["epoch"], h["val_loss"], color=ORANGE, label="val BCE (known)")
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("Epoch")
            ax.legend(fontsize=7)
            k += 1
        if simclr.exists():
            h = pd.read_csv(simclr)
            ax = axes[0, k]
            ax.plot(h["epoch"], h["loss"], color=BLUE)
            ax.set_title("SimCLR pre-training loss", fontsize=9.5)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("NT-Xent")
            ax = axes[0, k + 1]
            if "knn_monitor_macro_f1" in h:
                hh = h.dropna(subset=["knn_monitor_macro_f1"])
                ax.plot(hh["epoch"], hh["knn_monitor_macro_f1"], color=BLUE, marker="o")
            ax.set_title("kNN monitor (logged only, not used)", fontsize=9.5)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("macro-F1 (known val subset)")
        fig.tight_layout()
        save_fig(fig, "results_training_curves_ae_ssl")


# ======================================================================================
def osr_figures():
    p = OSR_DIR / "osr_summary.csv"
    if not p.exists():
        return
    summ = pd.read_csv(p)
    systems = [s for s in ["CNN (supervised)", "CNN (SimCLR init, fine-tuned)", "MLP (supervised)",
                           "SimCLR frozen + linear probe", "CAE-pool frozen + linear probe", "CAE (known classes)"]
               if s in set(summ["system"])]
    methods = ["MSP", "Entropy", "Energy", "Max-logit", "Mahalanobis", "kNN (k=10)", "AE reconstruction (MSE)"]
    H = np.full((len(systems), len(methods)), np.nan)
    S = np.full_like(H, np.nan)
    for i, s in enumerate(systems):
        for j, m in enumerate(methods):
            r = summ[(summ.system == s) & (summ.method == m)]
            if len(r):
                H[i, j], S[i, j] = r["auroc_mean"].values[0], r["auroc_std"].values[0]
    fig, ax = plt.subplots(figsize=(10.2, 0.55 * len(systems) + 1.6))
    im = ax.imshow(H, cmap=SEQ_CMAP, vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m.replace(" (MSE)", "") for m in methods], rotation=20, ha="right")
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels(systems)
    ax.grid(False)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if np.isfinite(H[i, j]):
                t = f"{H[i, j]:.3f}" + (f"\n±{S[i, j]:.3f}" if np.isfinite(S[i, j]) and S[i, j] > 0 else "")
                ax.text(j, i, t, ha="center", va="center", fontsize=7.2, color="white" if H[i, j] > 0.82 else INK2)
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=MUTED)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="AUROC")
    ax.set_title("Unknown-defect detection AUROC (test; known = 7 classes, unknown = Donut + Scratch)")
    save_fig(fig, "osr_auroc_heatmap")

    # ROC / PR curves of the key detectors
    sel = [("cnn_open7_s0", "MSP", "CNN · MSP"), ("cnn_open7_s0", "Energy", "CNN · Energy"),
           ("cnn_open7_s0", "Mahalanobis", "CNN · Mahalanobis"), ("cnn_open7_s0", "kNN (k=10)", "CNN · kNN"),
           ("cnn_open7_s0_simclr_ft", "kNN (k=10)", "SimCLR-FT CNN · kNN"),
           ("simclr_linear_open7_s0", "kNN (k=10)", "SimCLR frozen · kNN"),
           ("cae_known_open7_s0", "AE reconstruction (MSE)", "CAE · reconstruction")]
    curves = []
    for tag, m, lab in sel:
        f = EXP_RESULT_DIR / f"osr_scores_{tag}.npz"
        if f.exists():
            d = np.load(f, allow_pickle=True)
            if f"{m}|test" in d:
                curves.append((lab, d[f"{m}|test"], d[f"{m}|test_unk"], d["test_unk_names"]))
    if curves:
        from sklearn.metrics import precision_recall_curve
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for k, (lab, sk, su, _) in enumerate(curves):
            fpr, tpr = roc_points(sk, su)
            from evaluate import fast_auroc
            axes[0].plot(fpr, tpr, color=PALETTE[k], label=f"{lab} ({fast_auroc(sk, su):.3f})", lw=1.5)
            yb = np.r_[np.zeros(len(sk)), np.ones(len(su))]
            pr, rc, _ = precision_recall_curve(yb, np.r_[sk, su])
            axes[1].plot(rc, pr, color=PALETTE[k], label=lab, lw=1.5)
        axes[0].plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
        axes[0].set_xlabel("Known wafers flagged as unknown (FPR)")
        axes[0].set_ylabel("Unknown wafers detected (TPR)")
        axes[0].set_title("(a) ROC, seed 0 (legend: AUROC)")
        axes[0].legend(fontsize=7, loc="lower right")
        base = len(curves[0][2]) / (len(curves[0][1]) + len(curves[0][2]))
        axes[1].axhline(base, color=MUTED, lw=0.8, ls=":")
        axes[1].set_xlabel("Recall (unknown)")
        axes[1].set_ylabel("Precision (unknown)")
        axes[1].set_title(f"(b) Precision-recall, unknown = positive (prevalence {base:.3%})")
        axes[1].set_yscale("log")
        fig.tight_layout()
        save_fig(fig, "osr_roc_pr_curves")

        # score distributions
        n = len(curves)
        fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.3 * ((n + 1) // 2), 5.2), squeeze=False)
        for ax, (lab, sk, su, names) in zip(axes.ravel(), curves):
            lo, hi = np.percentile(np.r_[sk, su], [0.5, 99.5])
            bins = np.linspace(lo, hi, 50)
            ax.hist(sk, bins=bins, density=True, histtype="stepfilled", color="#cde2fb", edgecolor=BLUE, lw=1,
                    label="known (test)")
            ax.hist(su[names == "Donut"], bins=bins, density=True, histtype="step", color=ORANGE, lw=1.5,
                    label="Donut (unknown)")
            ax.hist(su[names == "Scratch"], bins=bins, density=True, histtype="step", color=AQUA, lw=1.5,
                    label="Scratch (unknown)")
            ax.set_title(lab, fontsize=9)
            ax.set_yticks([])
            ax.set_xlabel("score (higher = more unknown)", fontsize=8)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        save_fig(fig, "osr_score_distributions")

    # SSL vs supervised comparison
    comp = [("CNN (supervised)", "CNN scratch"), ("CNN (SimCLR init, fine-tuned)", "CNN SimCLR-init (fine-tuned)"),
            ("SimCLR frozen + linear probe", "SimCLR frozen encoder")]
    comp = [c for c in comp if c[0] in set(summ["system"])]
    if len(comp) >= 2:
        ms = ["MSP", "Energy", "Mahalanobis", "kNN (k=10)"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        x = np.arange(len(ms))
        w = 0.8 / len(comp)
        for k, (sname, lab) in enumerate(comp):
            for ax, met in zip(axes, ["auroc", "fpr95"]):
                vals = [summ[(summ.system == sname) & (summ.method == m)][f"{met}_mean"].values for m in ms]
                errs = [summ[(summ.system == sname) & (summ.method == m)][f"{met}_std"].values for m in ms]
                vals = [v[0] if len(v) else np.nan for v in vals]
                errs = [e[0] if len(e) and np.isfinite(e[0]) else 0 for e in errs]
                ax.bar(x + (k - (len(comp) - 1) / 2) * w, vals, width=w * 0.92, yerr=errs, color=PALETTE[k],
                       label=lab, edgecolor="white", error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        axes[0].set_ylabel("AUROC (higher is better)")
        axes[0].set_ylim(0.5, 1.0)
        axes[1].set_ylabel("FPR at 95% TPR (lower is better)")
        axes[1].set_ylim(0, 1.0)
        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(["MSP", "Energy", "Mahalanobis", "kNN"])
            ax.grid(axis="x", visible=False)
        axes[0].legend(fontsize=7.5, loc="lower left")
        axes[0].set_title("(a) Separation of unknown vs known wafers")
        axes[1].set_title("(b) Unknowns accepted at 95% known retention")
        fig.tight_layout()
        save_fig(fig, "ssl_vs_supervised_osr")

    # unknown -> assigned known class
    p2 = OSR_DIR / "unknown_assigned_known_class.csv"
    if p2.exists():
        a = pd.read_csv(p2)
        a = a[a["tag"] == "cnn_open7_s0"]
        if len(a):
            M = a.set_index("unknown_class")[[c for c in KNOWN_CLASSES if c in a]].reindex(columns=KNOWN_CLASSES).fillna(0)
            fig, ax = plt.subplots(figsize=(7.4, 1.9))
            im = ax.imshow(M.values, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(KNOWN_CLASSES)))
            ax.set_xticklabels(display_names(KNOWN_CLASSES))
            ax.set_yticks(range(len(M)))
            ax.set_yticklabels([f"{u} (unknown)" for u in M.index])
            ax.grid(False)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if M.values[i, j] > 0.55 else INK2)
            ax.set_title("Known class assigned by the closed-set CNN to unseen defect types (seed 0)")
            save_fig(fig, "osr_unknown_assignment")


def tsne_figure():
    from sklearn.manifold import TSNE
    specs = [("cnn_open7_s0", "(a) Supervised CNN features"), ("simclr_linear_open7_s0", "(b) SimCLR features (frozen)"),
             ("cnn_open7_s0_simclr_ft", "(c) SimCLR-init CNN, fine-tuned")]
    specs = [s for s in specs if (EXP_RESULT_DIR / f"{s[0]}_outputs.npz").exists()]
    if not specs:
        return
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv").set_index("row")
    fig, axes = plt.subplots(1, len(specs), figsize=(4.3 * len(specs), 4.3), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (tag, title) in zip(axes[0], specs):
        d = np.load(EXP_RESULT_DIR / f"{tag}_outputs.npz")
        yk = d["test_y"]
        keep = np.concatenate([rng.choice(np.where(yk == c)[0], min(400, (yk == c).sum()), replace=False)
                               for c in np.unique(yk)])
        Fk = d["test_features"][keep].astype(np.float32)
        Fu = d["test_unk_features"].astype(np.float32)
        names = sp.loc[d["test_unk_rows"], "failureType"].values
        Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
            np.r_[Fk, Fu] / np.linalg.norm(np.r_[Fk, Fu], axis=1, keepdims=True))
        zk, zu = Z[:len(Fk)], Z[len(Fk):]
        ax.scatter(zk[:, 0], zk[:, 1], s=4, color="#86b6ef", alpha=0.55, linewidths=0, label="known (7 classes)")
        ax.scatter(zu[names == "Donut", 0], zu[names == "Donut", 1], s=11, color=ORANGE, linewidths=0, label="Donut (unknown)")
        ax.scatter(zu[names == "Scratch", 0], zu[names == "Scratch", 1], s=11, color=AQUA, linewidths=0,
                   label="Scratch (unknown)")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    axes[0, 0].legend(fontsize=7.5, loc="lower left", markerscale=2)
    fig.suptitle("t-SNE of penultimate features (test set; 400 known wafers per class + all unknown wafers)",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save_fig(fig, "osr_tsne_features")


def failure_cases():
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv").set_index("row")
    f = EXP_RESULT_DIR / "cnn_closed9_s0_outputs.npz"
    if f.exists():
        from scipy.special import softmax
        d = np.load(f)
        P = softmax(d["test_logits"], axis=1)
        pred, y = P.argmax(1), d["test_y"]
        wrong = np.where(pred != y)[0]
        conf = P[wrong, pred[wrong]]
        order = wrong[np.argsort(-conf)][:24]
        fig, axes = plt.subplots(3, 8, figsize=(12.5, 5.4))
        for ax, i in zip(axes.ravel(), order):
            plot_tensor(ax, X[d["test_rows"][i]], f"{DISPLAY[CLASSES_ALL[y[i]]]} → {DISPLAY[CLASSES_ALL[pred[i]]]}\n"
                                                  f"p={P[i, pred[i]]:.2f}", fontsize=7)
        fig.suptitle("Most confident CNN errors on the closed-set test split (true → predicted)", fontsize=10)
        fig.tight_layout()
        save_fig(fig, "error_analysis_closed9_cnn")
    g = EXP_RESULT_DIR / "osr_scores_cnn_open7_s0.npz"
    h = EXP_RESULT_DIR / "cnn_open7_s0_outputs.npz"
    if g.exists() and h.exists():
        s = np.load(g, allow_pickle=True)
        d = np.load(h)
        su, sk, names = s["MSP|test_unk"], s["MSP|test"], s["test_unk_names"]
        pred_u = d["test_unk_logits"].argmax(1)
        thr = np.quantile(s["MSP|val"], 0.95)
        acc_idx = np.argsort(su)[:8]           # unknowns accepted most confidently
        det_idx = np.argsort(-su)[:8]          # unknowns detected most confidently
        rej_idx = np.argsort(-sk)[:8]          # known wafers rejected most strongly
        fig, axes = plt.subplots(3, 8, figsize=(12.5, 5.6))
        for ax, i in zip(axes[0], det_idx):
            plot_tensor(ax, X[d["test_unk_rows"][i]], f"{names[i]}: flagged\nMSP={1 - su[i]:.2f}", fontsize=7)
        for ax, i in zip(axes[1], acc_idx):
            plot_tensor(ax, X[d["test_unk_rows"][i]], f"{names[i]} → {DISPLAY[KNOWN_CLASSES[pred_u[i]]]}\n"
                                                      f"MSP={1 - su[i]:.2f}", fontsize=7)
        for ax, i in zip(axes[2], rej_idx):
            plot_tensor(ax, X[d["test_rows"][i]], f"{DISPLAY[KNOWN_CLASSES[d['test_y'][i]]]}: rejected\n"
                                                  f"MSP={1 - sk[i]:.2f}", fontsize=7)
        axes[0, 0].set_ylabel("unknown,\ndetected", fontsize=8, color=INK2)
        axes[1, 0].set_ylabel("unknown,\naccepted", fontsize=8, color=INK2)
        axes[2, 0].set_ylabel("known,\nrejected", fontsize=8, color=INK2)
        fig.suptitle(f"Open-set error analysis, CNN + MSP (threshold MSP < {1 - thr:.3f} from known validation data)",
                     fontsize=10)
        fig.tight_layout()
        save_fig(fig, "error_analysis_open_set")


def ae_reconstructions():
    import torch
    from models import ConvAutoencoder
    ck = ROOT / "models" / "checkpoints" / "cae_known_open7_s0.pt"
    if not ck.exists():
        return
    X = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    ae = ConvAutoencoder()
    ae.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["state_dict"])  # own checkpoint (stores cfg)
    ae.eval()
    picks = []
    for c in ["none", "Center", "Edge-Ring", "Loc", "Donut", "Scratch"]:
        r = sp[(sp.split == "test") & (sp.failureType == c)]["row"].values
        picks += [(c, int(v)) for v in np.random.default_rng(1).choice(r, 2, replace=False)]
    fig, axes = plt.subplots(2, len(picks), figsize=(1.3 * len(picks), 3.0))
    with torch.no_grad():
        for j, (c, r) in enumerate(picks):
            x = torch.tensor(np.asarray(X[r]), dtype=torch.float32)[None] / 255
            rec = torch.sigmoid(ae(x)[0])[0].numpy()
            mse = float(((rec - x[0].numpy()) ** 2).mean())
            plot_tensor(axes[0, j], x[0].numpy(), f"{DISPLAY[c]}" + (" (unk.)" if c in ("Donut", "Scratch") else ""),
                        fontsize=7)
            plot_tensor(axes[1, j], rec, f"MSE {mse:.4f}", fontsize=7)
    axes[0, 0].set_ylabel("input", fontsize=8)
    axes[1, 0].set_ylabel("reconstruction", fontsize=8)
    fig.suptitle("Convolutional autoencoder trained on known classes: inputs and reconstructions", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "ae_reconstructions")


def label_efficiency():
    rows = []
    for t in tags(r"^cnn_open7_s\d+_frac[\d.]+(_simclr_ft)?$"):
        m = load_json(METRIC_DIR / f"{t}.json")
        frac = float(re.search(r"frac([\d.]+)", t).group(1))
        rows.append({"tag": t, "fraction": frac, "init": "SimCLR" if t.endswith("simclr_ft") else "scratch",
                     "seed": int(re.search(r"_s(\d+)", t).group(1)), "test_macro_f1": m["test"]["macro_f1"]})
    for t in tags(r"^cnn_open7_s\d+(_simclr_ft)?$"):
        m = load_json(METRIC_DIR / f"{t}.json")
        rows.append({"tag": t, "fraction": 1.0, "init": "SimCLR" if t.endswith("simclr_ft") else "scratch",
                     "seed": int(re.search(r"_s(\d+)", t).group(1)), "test_macro_f1": m["test"]["macro_f1"]})
    if not any(r["fraction"] < 1 for r in rows):
        return
    df = pd.DataFrame(rows)
    p = OSR_DIR / "osr_label_efficiency.csv"
    if p.exists():
        o = pd.read_csv(p)
        df = df.merge(o, on="tag", how="left")
    df.to_csv(RESULTS_DIR / "label_efficiency.csv", index=False)
    g = df.groupby(["init", "fraction"])
    cols = ["test_macro_f1"] + [c for c in ("auroc_msp", "auroc_knn") if c in df]
    agg = g[cols].agg(["mean", "std"])
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.3), squeeze=False)
    for ax, c, title in zip(axes[0], cols, ["Known-class test macro-F1", "Unknown AUROC (MSP)", "Unknown AUROC (kNN)"]):
        for k, init in enumerate(["scratch", "SimCLR"]):
            if init in agg.index.get_level_values(0):
                a = agg.loc[init]
                ax.errorbar(a.index, a[(c, "mean")], yerr=a[(c, "std")].fillna(0), color=PALETTE[k], marker="o",
                            capsize=2.5, label="random init" if init == "scratch" else "SimCLR init")
        ax.set_xscale("log")
        ax.set_xlabel("Fraction of labelled training wafers")
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "ssl_label_efficiency")


if __name__ == "__main__":
    for fn in (closed_set_comparison, known_class_open7_comparison, training_curves, osr_figures, tsne_figure,
               failure_cases, ae_reconstructions, label_efficiency):
        try:
            fn()
            print(f"[ok] {fn.__name__}")
        except Exception as e:  # keep going; report
            import traceback
            print(f"[FAILED] {fn.__name__}: {e}")
            traceback.print_exc()
