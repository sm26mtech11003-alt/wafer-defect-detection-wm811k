"""Evaluation metrics.

Two strictly separated evaluation questions are answered:
1. Known-class (closed-set) classification: accuracy, balanced accuracy, macro / weighted
   precision-recall-F1, per-class F1, confusion matrices, classification reports.
2. Unknown-defect detection (open-set): a score s(x) (higher = more likely unknown) is evaluated
   with threshold-free metrics (AUROC, AUPR-Out, AUPR-In, FPR@95%TPR) and, at a threshold that is
   chosen on the *known-class validation set only*, with precision / recall / F1 / confusion matrix
   of the binary decision "unknown vs known".  Unknown wafers are only ever *flagged*; they are
   never credited with a class label they were not trained on.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)


# --------------------------------------------------------------------------------------
# Closed-set classification
# --------------------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, class_names) -> dict:
    labels = np.arange(len(class_names))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted",
                                                    zero_division=0)
    defect = labels[np.array([c != "none" for c in class_names])]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": mp, "macro_recall": mr, "macro_f1": mf,
        "weighted_precision": wp, "weighted_recall": wr, "weighted_f1": wf,
        "defect_macro_f1": f1_score(y_true, y_pred, labels=defect, average="macro", zero_division=0),
        "per_class": {c: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                      for i, c in enumerate(class_names)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def classification_report_text(y_true, y_pred, class_names, digits=4) -> str:
    return classification_report(y_true, y_pred, labels=np.arange(len(class_names)), target_names=class_names,
                                 digits=digits, zero_division=0)


# --------------------------------------------------------------------------------------
# Unknown detection
# --------------------------------------------------------------------------------------
def fpr_at_tpr(scores_known, scores_unknown, tpr: float = 0.95) -> float:
    """FPR95: fraction of UNKNOWN samples wrongly accepted as known when the threshold keeps
    ``tpr`` of the KNOWN samples (standard OOD-detection definition; score: higher = unknown)."""
    thr = np.quantile(scores_known, tpr)
    return float(np.mean(scores_unknown <= thr))


def osr_metrics(scores_known, scores_unknown) -> dict:
    """Threshold-free separation metrics.  Positive class = UNKNOWN for AUROC / AUPR-Out."""
    sk, su = np.asarray(scores_known, float), np.asarray(scores_unknown, float)
    y = np.r_[np.zeros(len(sk)), np.ones(len(su))]
    s = np.r_[sk, su]
    return {"auroc": roc_auc_score(y, s), "aupr_out": average_precision_score(y, s),
            "aupr_in": average_precision_score(1 - y, -s), "fpr95": fpr_at_tpr(sk, su, 0.95),
            "n_known": len(sk), "n_unknown": len(su)}


def threshold_from_known_val(scores_known_val, tpr: float = 0.95) -> float:
    """Operating threshold chosen WITHOUT any unknown data: accept ``tpr`` of known validation wafers."""
    return float(np.quantile(scores_known_val, tpr))


def threshold_metrics(scores_known, scores_unknown, thr: float) -> dict:
    """Binary decision 'unknown if score > thr' evaluated with UNKNOWN as the positive class."""
    sk, su = np.asarray(scores_known), np.asarray(scores_unknown)
    tp = int(np.sum(su > thr))
    fn = int(np.sum(su <= thr))
    fp = int(np.sum(sk > thr))
    tn = int(np.sum(sk <= thr))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"threshold": thr, "unknown_precision": prec, "unknown_recall": rec, "unknown_f1": f1,
            "known_false_rejection_rate": fp / max(fp + tn, 1), "unknown_false_acceptance_rate": fn / max(tp + fn, 1),
            "confusion_known_unknown": [[tn, fp], [fn, tp]]}


def fast_auroc(scores_known, scores_unknown) -> float:
    """AUROC via the Mann-Whitney U statistic (ties get average ranks)."""
    from scipy.stats import rankdata
    s = np.r_[scores_known, scores_unknown]
    r = rankdata(s)
    n0, n1 = len(scores_known), len(scores_unknown)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def bootstrap_auroc(scores_known, scores_unknown, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap CI for AUROC (resampling known and unknown sets independently)."""
    rng = np.random.default_rng(seed)
    sk, su = np.asarray(scores_known), np.asarray(scores_unknown)
    vals = [fast_auroc(sk[rng.integers(0, len(sk), len(sk))], su[rng.integers(0, len(su), len(su))])
            for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def open_set_metrics(y_true_open, pred_closed, scores, thr, n_known: int) -> dict:
    """(K+1)-way evaluation: known wafers must get their class, unknown wafers (label n_known)
    must be rejected.  pred = n_known when score > thr."""
    pred = np.where(scores > thr, n_known, pred_closed)
    labels = np.arange(n_known + 1)
    return {"open_macro_f1": f1_score(y_true_open, pred, labels=labels, average="macro", zero_division=0),
            "open_accuracy": accuracy_score(y_true_open, pred),
            "known_accuracy_after_rejection": float(np.mean(pred[y_true_open < n_known] ==
                                                            y_true_open[y_true_open < n_known])),
            "confusion_open": confusion_matrix(y_true_open, pred, labels=labels).tolist()}


def roc_points(scores_known, scores_unknown):
    y = np.r_[np.zeros(len(scores_known)), np.ones(len(scores_unknown))]
    fpr, tpr, _ = roc_curve(y, np.r_[scores_known, scores_unknown])
    return fpr, tpr
