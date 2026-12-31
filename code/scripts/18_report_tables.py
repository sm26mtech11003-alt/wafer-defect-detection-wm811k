"""LaTeX tables for the final report, generated directly from the saved results (no hand-copied numbers).

    python scripts/18_report_tables.py --out <latex folder>/tables
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from utils import CLASSES_ALL, EXP_RESULT_DIR, KNOWN_CLASSES, RESULTS_DIR, SPLITS_DIR  # noqa: E402

OSR = RESULTS_DIR / "unknown_detection_results"


def f3(x):
    return f"{x:.3f}"


def pm(m, s):
    return f"{m:.3f}$\\pm${s:.3f}" if pd.notna(s) and s > 0 else f"{m:.3f}"


def per_class_f1(pairs):
    """Mean per-class F1 over (y_true, y_pred) pairs (one pair per seed)."""
    return np.mean([f1_score(y, p, labels=np.arange(9), average=None, zero_division=0) for y, p in pairs], axis=0)


def tab_dataset():
    eda = pd.read_csv(RESULTS_DIR / "eda" / "eda_class_counts.csv").set_index("class")
    ss = json.loads((SPLITS_DIR / "split_summary.json").read_text())
    disp = {"none": "Normal"}
    lines = []
    tot = np.zeros(5, dtype=int)
    for c in CLASSES_ALL:
        cc = ss["class_counts"][c]
        orig = int(eda.loc[disp.get(c, c), "count"])
        vals = [orig, cc["train"] + cc["val"] + cc["test"], cc["train"], cc["val"], cc["test"]]
        tot += np.array(vals)
        name = disp.get(c, c) + ("$^\\dagger$" if c in ("Donut", "Scratch") else "")
        lines.append(f"{name} & " + " & ".join(f"{v:,}" for v in vals) + r" \\")
    body = "\n".join(lines)
    total = "Total & " + " & ".join(f"{v:,}" for v in tot) + r" \\"
    return rf"""\begin{{table}}[t]
\begin{{center}}
\begin{{footnotesize}}
\renewcommand{{\arraystretch}}{{1.15}}
\renewcommand{{\tabcolsep}}{{4.5pt}}
\caption{{Number of labelled wafers per class in WM-811K: in the original data, after removing duplicate maps, and in the lot-grouped split used in this report. $^\dagger$Classes held out as unknown in task T2.}}
\begin{{tabular}}{{|l|r|r|r|r|r|}}
\hline
Class & Original & De-dup. & Train & Val. & Test \\
\hline
{body}
\hline
{total}
\hline
\end{{tabular}}
\label{{tab:dataset}}
\end{{footnotesize}}
\end{{center}}
\end{{table}}
"""


def tab_closed():
    perf = pd.read_csv(RESULTS_DIR / "performance_comparison.csv").set_index("model")
    rows = []
    # CNN / MLP (three seeds) and the 20k-cap CNN
    def deep(tags):
        pairs = []
        for t in tags:
            d = np.load(EXP_RESULT_DIR / f"{t}_outputs.npz")
            pairs.append((d["test_y"], d["test_logits"].argmax(1)))
        return per_class_f1(pairs)

    def conv(m):
        p = np.load(EXP_RESULT_DIR / f"conventional_closed9_{m}_hc_preds.npz", allow_pickle=True)
        return per_class_f1([(p["test_true"], p["test_pred"])])

    spec = [("CNN (proposed)", "CNN (3 seeds)", "maps", deep([f"cnn_closed9_s{s}" for s in range(3)])),
            ("CNN (same 20k-none subset)", "CNN, Normal $\\le$20k", "maps", deep(["cnn_closed9_s0_cap20k"])),
            ("Random Forest [hc]", "Random forest", "feat.", conv("rf")),
            ("Gradient Boosting (HGB) [hc]", "Grad.\\ boosting", "feat.", conv("hgb")),
            ("SVM (RBF) [hc]", "SVM (RBF)", "feat.", conv("svm")),
            ("MLP (sklearn) [hc]", "MLP", "feat.", conv("mlp")),
            ("K-Nearest Neighbours [hc]", "$k$-NN", "feat.", conv("knn")),
            ("Decision Tree [hc]", "Decision tree", "feat.", conv("dt")),
            ("Logistic Regression [hc]", "Logistic reg.", "feat.", conv("lr")),
            ("MLP (PyTorch, pixels)", "Deep MLP (3 seeds)", "pixels", deep([f"mlp_closed9_s{s}" for s in range(3)]))]
    best = {}
    for key, name, inp, pc in spec:
        r = perf.loc[key]
        rows.append((name, inp, r["val_macro_f1"], r["test_macro_f1"], r["test_macro_f1_std"], r["test_accuracy"], pc))
    pcs = np.array([r[6] for r in rows])
    best_col = pcs.max(0)
    lines = []
    for i, (name, inp, v, t, ts, a, pc) in enumerate(rows):
        cells = [f"\\textbf{{{x:.3f}}}" if abs(x - best_col[j]) < 5e-4 else f"{x:.3f}" for j, x in enumerate(pc)]
        tm = pm(t, ts)
        if i == 0:
            tm = f"\\textbf{{{t:.3f}}}$\\pm${ts:.3f}"
        lines.append(f"{name} & {inp} & {v:.3f} & {tm} & {a:.3f} & " + " & ".join(cells) + r" \\")
        if i == 1:
            lines.append(r"\hline")
    body = "\n".join(lines)
    return rf"""\begin{{table*}}[t]
\begin{{center}}
\begin{{footnotesize}}
\renewcommand{{\arraystretch}}{{1.15}}
\renewcommand{{\tabcolsep}}{{3.4pt}}
\caption{{Classification of the nine known classes on the test split. Val.: validation macro-F1, which was used for model selection. The per-class columns give the test F1 score (averaged over the seeds for models run with three seeds), and the best value in each column is in bold. maps: $2\times64\times64$ resampled maps; feat.: the 90 handcrafted features, which were the best input for every conventional model.}}
\begin{{tabular}}{{|l|c|c|c|c|ccccccccc|}}
\hline
 & & & \multicolumn{{2}}{{c|}}{{Test}} & \multicolumn{{9}}{{c|}}{{Per-class test F1}} \\
\cline{{4-14}}
Model & Input & Val. & Macro-F1 & Acc. & Normal & Center & Donut & E-Loc & E-Ring & Loc & N-full & Random & Scratch \\
\hline
{body}
\hline
\end{{tabular}}
\label{{tab:closed}}
\end{{footnotesize}}
\end{{center}}
\end{{table*}}
"""


def tab_unknown():
    s = pd.read_csv(OSR / "osr_summary.csv")
    spec = [("Random Forest (features)", "MSP", "RF", "MSP"),
            ("Gradient Boosting (features)", "MSP", "HGB", "MSP"),
            ("SVM-RBF (features)", "SVM margin", "SVM", "Margin"),
            ("KNN (features)", "MSP", "$k$-NN", "MSP"),
            None,
            ("CNN (supervised)", "MSP", "CNN", "MSP"),
            ("CNN (supervised)", "Energy", "CNN", "Energy"),
            ("CNN (supervised)", "Max-logit", "CNN", "Max-logit"),
            ("CNN (supervised)", "Mahalanobis", "CNN", "Mahal."),
            ("CNN (supervised)", "kNN (k=10)", "CNN", "$k$NN"),
            ("MLP (supervised)", "MSP", "MLP$^\\ast$", "MSP"),
            ("CAE (known classes)", "AE reconstruction (MSE)", "CAE", "Error")]
    best_auroc = s["auroc_mean"].max()
    lines = []
    for sp_ in spec:
        if sp_ is None:
            lines.append(r"\hline")
            continue
        sysn, meth, name, score = sp_
        r = s[(s.system == sysn) & (s.method == meth)].iloc[0]
        au = pm(r["auroc_mean"], r["auroc_std"])
        if abs(r["auroc_mean"] - best_auroc) < 1e-9:
            au = f"\\textbf{{{r['auroc_mean']:.3f}}}"
        lines.append(f"{name} & {score} & {au} & {f3(r['fpr95_mean'])} & {100 * r['unknown_recall_mean']:.1f} & "
                     f"{100 * r['known_false_rejection_mean']:.1f} & {100 * r['Donut_detection_rate_mean']:.1f} & "
                     f"{100 * r['Scratch_detection_rate_mean']:.1f}" + r" \\")
    body = "\n".join(lines)
    return rf"""\begin{{table}}[t]
\begin{{center}}
\begin{{footnotesize}}
\renewcommand{{\arraystretch}}{{1.15}}
\renewcommand{{\tabcolsep}}{{3.2pt}}
\caption{{Unknown-defect detection on the test split (33,062 known and 348 unknown wafers). Rec., FRR, Don.\ and Scr.\ give the percentage of unknown, known, Donut and Scratch wafers flagged at $\tau$ from (\ref{{eq:thr}}). RF, HGB, SVM and $k$-NN use the handcrafted features, and MLP$^\ast$ is the deep MLP on pixels. Deep models are averaged over three seeds.}}
\begin{{tabular}}{{|l|l|c|c|c|c|c|c|}}
\hline
Model & Score & AUROC & FPR95 & Rec. & FRR & Don. & Scr. \\
\hline
{body}
\hline
\end{{tabular}}
\label{{tab:unknown}}
\end{{footnotesize}}
\end{{center}}
\end{{table}}
"""


def tab_ssl():
    s = pd.read_csv(OSR / "osr_summary.csv")
    k7 = pd.read_csv(RESULTS_DIR / "known_class_comparison_open7.csv").set_index("model")
    spec = [("CNN (supervised)", "CNN (scratch)"),
            ("CNN (SimCLR init, fine-tuned)", "CNN (SimCLR init, fine-tuned)"),
            ("SimCLR frozen + linear probe", "SimCLR frozen + linear probe")]
    rows = [("Known macro-F1", [pm(k7.loc[k]["test_macro_f1"], k7.loc[k]["test_macro_f1_std"]) for _, k in spec])]
    for meth, lab in (("MSP", "AUROC, MSP"), ("Energy", "AUROC, Energy"), ("Mahalanobis", "AUROC, Mahal."),
                      ("kNN (k=10)", "AUROC, $k$NN")):
        cells = []
        for sysn, _ in spec:
            r = s[(s.system == sysn) & (s.method == meth)].iloc[0]
            cells.append(pm(r["auroc_mean"], r["auroc_std"]))
        rows.append((lab, cells))
    body = "\n".join(f"{lab} & " + " & ".join(c) + r" \\" + ("\n\\hline" if i == 0 else "")
                     for i, (lab, c) in enumerate(rows))
    return rf"""\begin{{table}}[t]
\begin{{center}}
\begin{{footnotesize}}
\renewcommand{{\arraystretch}}{{1.15}}
\renewcommand{{\tabcolsep}}{{3.5pt}}
\caption{{SimCLR pre-training compared with random initialisation (seven known classes, test split). The randomly initialised and the SimCLR-initialised CNNs are trained end-to-end with the same recipe (mean$\pm$std over three seeds), while the frozen SimCLR encoder is used with a linear classifier on top.}}
\begin{{tabular}}{{|l|c|c|c|}}
\hline
 & Random init & SimCLR init & SimCLR \\
 & (trained) & (fine-tuned) & (frozen) \\
\hline
{body}
\hline
\end{{tabular}}
\label{{tab:ssl}}
\end{{footnotesize}}
\end{{center}}
\end{{table}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "latex_tables"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tab_dataset", tab_dataset), ("tab_closed", tab_closed), ("tab_unknown", tab_unknown),
                     ("tab_ssl", tab_ssl)):
        (out / f"{name}.tex").write_text(fn(), encoding="utf-8")
        print("wrote", out / f"{name}.tex")


if __name__ == "__main__":
    main()
