"""Unknown-defect detection (open-set recognition) for every open-set model.

For every saved open-set run (logits + penultimate features of known-val, known-test, unknown-test),
every detector is evaluated with the SAME protocol:
  * threshold-free: AUROC, AUPR-Out (unknown = positive), AUPR-In, FPR@95%TPR;
  * operating point: threshold = 95th percentile of the known VALIDATION scores (no unknown data
    is used anywhere), then unknown precision / recall / F1, known false-rejection rate, the
    known-vs-unknown confusion matrix and the (K+1)-way open-set macro-F1;
  * per unknown class (Donut, Scratch) detection rate and AUROC.
Results are aggregated over seeds (mean +/- std).

    python scripts/08_unknown_detection.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import (bootstrap_auroc, classification_metrics, fast_auroc, open_set_metrics,  # noqa: E402
                      osr_metrics, threshold_from_known_val, threshold_metrics)
from unknown_detection import OUTPUT_SCORES, KNNDetector, MahalanobisDetector  # noqa: E402
from utils import (EXP_RESULT_DIR, KNOWN_CLASSES, OSR_DIR, SPLITS_DIR, UNKNOWN_CLASSES,  # noqa: E402
                   get_logger, LOG_DIR, save_json)

# system name -> regex for run tags (outputs files <tag>_outputs.npz)
SYSTEMS = {
    "CNN (supervised)": r"^cnn_open7_s\d+$",
    "MLP (supervised)": r"^mlp_open7_s\d+$",
    "CNN (SimCLR init, fine-tuned)": r"^cnn_open7_s\d+_simclr_ft$",
    "SimCLR frozen + linear probe": r"^simclr_linear_open7_s\d+$",
    "CAE-pool frozen + linear probe": r"^cae_pool_open7_s\d+$",
    "CAE (known classes)": r"^cae_known_open7_s\d+$",
}


def scores_for(d: dict, has_logits: bool, has_recon: bool) -> dict:
    """Return {method: {split: score array}} for one run."""
    parts = ("val", "test", "val_unk", "test_unk")
    out = {}
    if has_logits:
        for name, fn in OUTPUT_SCORES.items():
            out[name] = {p: fn(d[f"{p}_logits"].astype(np.float64)) for p in parts}
    if "train_ref_features" in d:
        ref = d["train_ref_features"].astype(np.float32)
        maha = MahalanobisDetector().fit(ref, d["train_ref_y"])
        out["Mahalanobis"] = {p: maha.score(d[f"{p}_features"].astype(np.float32)) for p in parts}
        knn = KNNDetector(k=10).fit(ref)
        out["kNN (k=10)"] = {p: knn.score(d[f"{p}_features"].astype(np.float32)) for p in parts}
    if has_recon:
        out["AE reconstruction (MSE)"] = {p: d[f"{p}_mse_all"] for p in parts}
        out["AE reconstruction (fail-channel MSE)"] = {p: d[f"{p}_mse_fail"] for p in parts}
    # EXPLORATORY (post-hoc) fusion: mean percentile rank w.r.t. the KNOWN validation distribution of each score
    # (no unknown data, no tuned weights).  Reported separately from the main detectors.
    def pct(ref, x):
        s = np.sort(ref)
        return np.searchsorted(s, x, side="right") / len(s)
    for a, b, name in (("MSP", "Mahalanobis", "Fusion MSP+Mahalanobis (exploratory)"),
                       ("MSP", "kNN (k=10)", "Fusion MSP+kNN (exploratory)")):
        if a in out and b in out:
            out[name] = {p: 0.5 * (pct(out[a]["val"], out[a][p]) + pct(out[b]["val"], out[b][p])) for p in parts}
    return out


def evaluate_method(system, tag, seed, method, sc, unk_names, preds, K, log):
    """All open-set metrics for one score; threshold from KNOWN validation scores only."""
    om = osr_metrics(sc["test"], sc["test_unk"])
    thr = threshold_from_known_val(sc["val"], 0.95)
    tm = threshold_metrics(sc["test"], sc["test_unk"], thr)
    rec = {"system": system, "tag": tag, "seed": seed, "method": method,
           "auroc": om["auroc"], "aupr_out": om["aupr_out"], "aupr_in": om["aupr_in"], "fpr95": om["fpr95"],
           "unknown_precision": tm["unknown_precision"], "unknown_recall": tm["unknown_recall"],
           "unknown_f1": tm["unknown_f1"], "known_false_rejection": tm["known_false_rejection_rate"],
           "unknown_false_acceptance": tm["unknown_false_acceptance_rate"],
           "tn_fp_fn_tp": str(tm["confusion_known_unknown"]),
           "val_auroc_reference": osr_metrics(sc["val"], sc["val_unk"])["auroc"]}
    for u in UNKNOWN_CLASSES:
        m = unk_names == u
        rec[f"{u}_auroc"] = fast_auroc(sc["test"], sc["test_unk"][m])
        rec[f"{u}_detection_rate"] = float(np.mean(sc["test_unk"][m] > thr))
    if preds is not None:
        y_test, pred_test, pred_unk = preds
        y_open = np.r_[y_test, np.full(len(pred_unk), K)]
        om2 = open_set_metrics(y_open, np.r_[pred_test, pred_unk], np.r_[sc["test"], sc["test_unk"]], thr, K)
        rec["open_set_macro_f1"] = om2["open_macro_f1"]
        rec["known_acc_after_rejection"] = om2["known_accuracy_after_rejection"]
        km = classification_metrics(y_test, pred_test, KNOWN_CLASSES)
        rec["known_test_macro_f1"], rec["known_test_accuracy"] = km["macro_f1"], km["accuracy"]
    if seed == 0:
        lo, hi = bootstrap_auroc(sc["test"], sc["test_unk"], n_boot=500)
        rec["auroc_ci95_low"], rec["auroc_ci95_high"] = lo, hi
    log.info(f"{tag:32s} {method:38s} AUROC={om['auroc']:.4f} FPR95={om['fpr95']:.4f} unkF1@thr={tm['unknown_f1']:.4f}")
    return rec


def main():
    log = get_logger("osr", LOG_DIR / "08_unknown_detection.log")
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv").set_index("row")
    K = len(KNOWN_CLASSES)
    rows, assign_rows, rej_rows = [], [], []
    for system, pat in SYSTEMS.items():
        tags = sorted(f.name[:-len("_outputs.npz")] for f in EXP_RESULT_DIR.glob("*_outputs.npz")
                      if re.match(pat, f.name[:-len("_outputs.npz")]))
        for tag in tags:
            d = dict(np.load(EXP_RESULT_DIR / f"{tag}_outputs.npz"))
            has_logits = "test_logits" in d
            has_recon = "test_mse_all" in d
            unk_names = sp.loc[d["test_unk_rows"], "failureType"].values
            S = scores_for(d, has_logits, has_recon)
            np.savez_compressed(EXP_RESULT_DIR / f"osr_scores_{tag}.npz",
                                **{f"{m}|{p}": v for m, sc in S.items() for p, v in sc.items()},
                                test_unk_names=unk_names)
            seed = int(re.search(r"_s(\d+)", tag).group(1))
            preds = ((d["test_y"], d["test_logits"].argmax(1), d["test_unk_logits"].argmax(1)) if has_logits else None)
            for method, sc in S.items():
                rows.append(evaluate_method(system, tag, seed, method, sc, unk_names, preds, K, log))
            if has_logits and seed == 0:  # which KNOWN classes are falsely rejected at the threshold?
                for method, sc in S.items():
                    thr = threshold_from_known_val(sc["val"], 0.95)
                    rej = {KNOWN_CLASSES[k]: float(np.mean(sc["test"][d["test_y"] == k] > thr)) for k in range(K)}
                    rej_rows.append({"system": system, "tag": tag, "method": method, **rej})
            if has_logits:  # which known class do unknown wafers get assigned to?
                pred_unk = d["test_unk_logits"].argmax(1)
                for u in UNKNOWN_CLASSES:
                    vc = pd.Series([KNOWN_CLASSES[k] for k in pred_unk[unk_names == u]]).value_counts(normalize=True)
                    assign_rows.append({"system": system, "tag": tag, "unknown_class": u, **vc.round(4).to_dict()})
    # conventional models (handcrafted features): classifier confidence (MSP / SVM margin), same protocol
    for m, sysname in (("rf", "Random Forest (features)"), ("hgb", "Gradient Boosting (features)"),
                       ("svm", "SVM-RBF (features)"), ("knn", "KNN (features)")):
        f = EXP_RESULT_DIR / f"conventional_open7_{m}_hc_preds.npz"
        if not f.exists():
            continue
        p = np.load(f, allow_pickle=True)
        sc = {"val": p["val_score"], "test": p["test_score"], "val_unk": p["val_unk_score"], "test_unk": p["test_unk_score"]}
        names = p["test_unk_name"]
        meth = "SVM margin" if m == "svm" else "MSP"
        np.savez_compressed(EXP_RESULT_DIR / f"osr_scores_conventional_{m}.npz",
                            **{f"{meth}|{k}": v for k, v in sc.items()}, test_unk_names=names)
        rows.append(evaluate_method(sysname, f"conventional_open7_{m}_hc", 0, meth, sc, names,
                                    (p["test_true"], p["test_pred"], p["test_unk_pred"]), K, log))
    df = pd.DataFrame(rows)
    df.to_csv(OSR_DIR / "osr_per_run.csv", index=False)
    pd.DataFrame(assign_rows).fillna(0).to_csv(OSR_DIR / "unknown_assigned_known_class.csv", index=False)
    pd.DataFrame(rej_rows).to_csv(OSR_DIR / "known_false_rejection_by_class.csv", index=False)
    metrics = ["auroc", "aupr_out", "aupr_in", "fpr95", "unknown_precision", "unknown_recall", "unknown_f1",
               "known_false_rejection", "open_set_macro_f1", "known_test_macro_f1", "Donut_auroc", "Scratch_auroc",
               "Donut_detection_rate", "Scratch_detection_rate", "val_auroc_reference"]
    metrics = [m for m in metrics if m in df]
    g = df.groupby(["system", "method"])
    summ = g[metrics].mean().add_suffix("_mean").join(g[metrics].std().add_suffix("_std")).join(
        g.size().rename("n_seeds"))
    summ = summ.reset_index().sort_values("auroc_mean", ascending=False)
    summ.to_csv(OSR_DIR / "osr_summary.csv", index=False)
    save_json({"n_runs": int(df["tag"].nunique()), "systems": list(SYSTEMS)}, OSR_DIR / "osr_meta.json")

    # ---------------- paired bootstrap: SimCLR vs supervised baseline on the SAME test wafers ----------------
    def paired(a_tag, b_tag, method, n_boot=1000, seed=0):
        A = np.load(EXP_RESULT_DIR / f"osr_scores_{a_tag}.npz", allow_pickle=True)
        B = np.load(EXP_RESULT_DIR / f"osr_scores_{b_tag}.npz", allow_pickle=True)
        ka, ua, kb, ub = A[f"{method}|test"], A[f"{method}|test_unk"], B[f"{method}|test"], B[f"{method}|test_unk"]
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(n_boot):
            ik, iu = rng.integers(0, len(ka), len(ka)), rng.integers(0, len(ua), len(ua))
            diffs.append(fast_auroc(kb[ik], ub[iu]) - fast_auroc(ka[ik], ua[iu]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return fast_auroc(ka, ua), fast_auroc(kb, ub), lo, hi

    prs = []
    for s in (0, 1, 2):
        a, b = f"cnn_open7_s{s}", f"cnn_open7_s{s}_simclr_ft"
        if (EXP_RESULT_DIR / f"osr_scores_{a}.npz").exists() and (EXP_RESULT_DIR / f"osr_scores_{b}.npz").exists():
            for m in ("MSP", "Energy", "Max-logit", "Mahalanobis", "kNN (k=10)"):
                x, y, lo, hi = paired(a, b, m)
                prs.append({"comparison": "SimCLR fine-tuned vs scratch CNN", "seed": s, "method": m,
                            "auroc_baseline": x, "auroc_ssl": y, "diff": y - x, "diff_ci95_low": lo, "diff_ci95_high": hi})
        c = "simclr_linear_open7_s0"
        if s == 0 and (EXP_RESULT_DIR / f"osr_scores_{c}.npz").exists() and (EXP_RESULT_DIR / f"osr_scores_{a}.npz").exists():
            for m in ("Mahalanobis", "kNN (k=10)", "MSP"):
                x, y, lo, hi = paired(a, c, m)
                prs.append({"comparison": "SimCLR frozen vs scratch CNN (seed 0)", "seed": 0, "method": m,
                            "auroc_baseline": x, "auroc_ssl": y, "diff": y - x, "diff_ci95_low": lo, "diff_ci95_high": hi})
    if prs:
        pd.DataFrame(prs).to_csv(OSR_DIR / "ssl_vs_supervised_paired_bootstrap.csv", index=False)
        log.info("\n" + pd.DataFrame(prs).round(4).to_string(index=False))

    # ---------------- label-efficiency runs (reduced labelled training sets) ----------------
    le = []
    for f in sorted(EXP_RESULT_DIR.glob("cnn_open7_s*_outputs.npz")):
        tag = f.name[:-len("_outputs.npz")]
        if not re.match(r"^cnn_open7_s\d+(_frac[\d.]+)?(_simclr_ft)?$", tag):
            continue
        d = dict(np.load(f))
        S = scores_for(d, True, False)
        le.append({"tag": tag, **{f"auroc_{k}": osr_metrics(S[m]["test"], S[m]["test_unk"])["auroc"]
                                  for k, m in (("msp", "MSP"), ("energy", "Energy"), ("maha", "Mahalanobis"),
                                               ("knn", "kNN (k=10)"))}})
    if le:
        pd.DataFrame(le).to_csv(OSR_DIR / "osr_label_efficiency.csv", index=False)
    log.info("\n" + summ[["system", "method", "auroc_mean", "auroc_std", "fpr95_mean", "unknown_f1_mean",
                          "n_seeds"]].to_string(index=False))


if __name__ == "__main__":
    main()
