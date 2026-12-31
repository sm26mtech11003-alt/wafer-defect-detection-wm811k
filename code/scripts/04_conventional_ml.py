"""Conventional machine learning on three input representations.

Models : KNN, SVM (RBF), Decision Tree, Random Forest, Gradient Boosting (HGB), Logistic
         Regression, MLP (scikit-learn).
Inputs : hc  = 90 handcrafted features (standardised),
         pix = flattened 32x32 failing-die coverage (1024-D),
         pca = 64 principal components of pix (PCA fitted on the training subset only).
Protocols:
  closed9 - all 9 WM-811K classes.
  open7   - trained on the 7 KNOWN classes only (Donut and Scratch withheld); known-class
            classification + unknown detection with confidence / feature-space scores.

Hyper-parameters are selected on the validation split (macro-F1); the test split is used once.
Training data: all defective training wafers + a random cap of 20,000 'none' wafers (SVM/KNN
cost is super-linear in n; 'none' maps are highly redundant).  Val/test keep the natural
class distribution.

    python scripts/04_conventional_ml.py --protocol closed9
    python scripts/04_conventional_ml.py --protocol open7
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

from evaluate import (classification_metrics, classification_report_text, osr_metrics,  # noqa: E402
                      threshold_from_known_val, threshold_metrics)
from models import conventional_grid  # noqa: E402
from utils import (CLASSES_ALL, CLS_REPORT_DIR, CM_DIR, CONFIG_DIR, DATA_PROCESSED, EXP_RESULT_DIR,  # noqa: E402
                   FINAL_MODEL_DIR, GLOBAL_SEED, KNOWN_CLASSES, LOG_DIR, METRIC_DIR, OSR_DIR, RESULTS_DIR,
                   SPLITS_DIR, UNKNOWN_CLASSES, get_logger, save_json)

REPS_FOR = {"knn": ["hc", "pca", "pix"], "svm": ["hc", "pca"], "dt": ["hc", "pca", "pix"],
            "rf": ["hc", "pca", "pix"], "hgb": ["hc", "pca"], "lr": ["hc", "pca", "pix"], "mlp": ["hc", "pca"]}
MODEL_DIR = FINAL_MODEL_DIR / "conventional"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_data(protocol: str, none_cap: int, log):
    sp = pd.read_csv(SPLITS_DIR / "labelled_split.csv")
    classes = CLASSES_ALL if protocol == "closed9" else KNOWN_CLASSES
    cidx = {c: i for i, c in enumerate(classes)}
    sub_path = SPLITS_DIR / f"conventional_train_subset_rows_cap{none_cap}.npy"
    if sub_path.exists():
        sub_rows = np.load(sub_path)
    else:
        tr = sp[sp["split"] == "train"]
        rng = np.random.default_rng(GLOBAL_SEED)
        none_rows = tr.loc[tr["failureType"] == "none", "row"].values
        keep_none = rng.choice(none_rows, size=min(none_cap, len(none_rows)), replace=False)
        sub_rows = np.sort(np.r_[tr.loc[tr["failureType"] != "none", "row"].values, keep_none])
        np.save(sub_path, sub_rows)
    sets = {}
    lab = sp.set_index("row")["failureType"]
    sets["train"] = np.array([r for r in sub_rows if lab[r] in cidx])
    for s in ("val", "test"):
        rows = sp.loc[(sp["split"] == s) & sp["failureType"].isin(classes), "row"].values
        sets[s] = rows
        if protocol == "open7":
            sets[s + "_unk"] = sp.loc[(sp["split"] == s) & sp["failureType"].isin(UNKNOWN_CLASSES), "row"].values
    y = {k: np.array([cidx.get(lab[r], -1) for r in v]) for k, v in sets.items()}
    unk_names = {k: np.array([lab[r] for r in v]) for k, v in sets.items() if k.endswith("_unk")}
    log.info(f"[{protocol}] sizes: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))

    F = np.load(DATA_PROCESSED / "features_handcrafted.npy", mmap_mode="r")
    X64 = np.load(DATA_PROCESSED / "labelled_64.npy", mmap_mode="r")

    def pix(rows):
        out = np.empty((len(rows), 1024), np.float32)
        for i in range(0, len(rows), 4096):
            r = rows[i:i + 4096]
            x = np.asarray(X64[r, 1], dtype=np.float32) / 255.0
            out[i:i + len(r)] = x.reshape(len(r), 32, 2, 32, 2).mean(axis=(2, 4)).reshape(len(r), -1)
        return out

    reps = {"hc": {}, "pix": {}, "pca": {}}
    scaler = StandardScaler().fit(np.asarray(F[sets["train"]]))
    for k, rows in sets.items():
        reps["hc"][k] = scaler.transform(np.asarray(F[rows])).astype(np.float32)
        reps["pix"][k] = pix(rows)
    pca = PCA(n_components=64, random_state=GLOBAL_SEED).fit(reps["pix"]["train"])
    for k in sets:
        reps["pca"][k] = pca.transform(reps["pix"][k]).astype(np.float32)
    info = {"pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "train_class_counts": {classes[i]: int((y["train"] == i).sum()) for i in range(len(classes))}}
    log.info(f"PCA(64) explained variance = {info['pca_explained_variance']:.3f}")
    return classes, sets, y, reps, unk_names, info, (scaler, pca)


def confidence_score(est, X):
    """Unknown score (higher = more unknown) from the classifier's confidence, plus the
    estimator's own closed-set prediction."""
    if hasattr(est, "predict_proba"):
        P = est.predict_proba(X)
        return 1.0 - P.max(axis=1), est.classes_[P.argmax(axis=1)], P
    D = est.decision_function(X)
    return -D.max(axis=1), est.predict(X), D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["closed9", "open7"], default="closed9")
    ap.add_argument("--models", default="lr,dt,knn,rf,hgb,mlp,svm")
    ap.add_argument("--none-cap", type=int, default=20000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    P = args.protocol
    log = get_logger(f"conv_{P}", LOG_DIR / f"04_conventional_{P}.log")
    classes, sets, y, reps, unk_names, info, prep = load_data(P, args.none_cap, log)
    save_json({"protocol": P, "none_cap": args.none_cap, "reps": REPS_FOR, "data_info": info,
               "selection": "validation macro-F1", "seed": GLOBAL_SEED},
              CONFIG_DIR / f"conventional_{P}.json")
    grid_csv = EXP_RESULT_DIR / f"conventional_{P}_grid.csv"
    grid_rows = pd.read_csv(grid_csv).to_dict("records") if grid_csv.exists() else []

    for mname in args.models.split(","):
        for rep in REPS_FOR[mname]:
            tag = f"conventional_{P}_{mname}_{rep}"
            mpath = METRIC_DIR / f"{tag}.json"
            if mpath.exists() and not args.force:
                log.info(f"skip {tag} (exists)")
                continue
            R = reps[rep]
            best = None
            for cfg, est in conventional_grid(mname, seed=GLOBAL_SEED):
                t0 = time.perf_counter()
                if mname == "mlp":
                    est.fit(R["train"], y["train"], sample_weight=compute_sample_weight("balanced", y["train"]))
                else:
                    est.fit(R["train"], y["train"])
                fit_s = time.perf_counter() - t0
                yv = est.predict(R["val"])
                mv = classification_metrics(y["val"], yv, classes)
                row = {"protocol": P, "model": mname, "rep": rep, "config": str(cfg), "val_macro_f1": mv["macro_f1"],
                       "val_accuracy": mv["accuracy"], "fit_seconds": fit_s}
                grid_rows.append(row)
                log.info(f"{tag} {cfg} -> val macroF1={mv['macro_f1']:.4f} acc={mv['accuracy']:.4f} fit={fit_s:.1f}s")
                if best is None or mv["macro_f1"] > best[0]:
                    best = (mv["macro_f1"], cfg, est, fit_s, mv)
                pd.DataFrame(grid_rows).to_csv(grid_csv, index=False)
            _, cfg, est, fit_s, mv = best
            t0 = time.perf_counter()
            est.predict(R["test"])
            inf_s = time.perf_counter() - t0
            s_te, yp_te, raw_te = confidence_score(est, R["test"])
            s_va, yp_va, _ = confidence_score(est, R["val"])
            mt = classification_metrics(y["test"], yp_te, classes)
            size_mb = len(pickle.dumps(est)) / 2 ** 20
            res = {"tag": tag, "protocol": P, "model": mname, "rep": rep, "best_config": cfg,
                   "val": mv, "test": mt, "fit_seconds": fit_s, "test_inference_seconds": inf_s,
                   "inference_ms_per_wafer": 1000 * inf_s / len(R["test"]), "model_size_mb": size_mb,
                   "n_train": int(len(y["train"]))}
            preds = {"val_true": y["val"], "val_pred": yp_va, "val_score": s_va, "test_true": y["test"],
                     "test_pred": yp_te, "test_score": s_te}
            if P == "open7":
                s_vu, _, _ = confidence_score(est, R["val_unk"])
                s_tu, yp_tu, _ = confidence_score(est, R["test_unk"])
                thr = threshold_from_known_val(s_va, 0.95)
                res["osr_msp_test"] = osr_metrics(s_te, s_tu)
                res["osr_msp_val_reference"] = osr_metrics(s_va, s_vu)
                res["osr_msp_threshold"] = threshold_metrics(s_te, s_tu, thr)
                res["unknown_assigned_to"] = {u: pd.Series([classes[k] for k in yp_tu[unk_names["test_unk"] == u]])
                                              .value_counts().to_dict() for u in UNKNOWN_CLASSES}
                preds.update({"val_unk_score": s_vu, "test_unk_score": s_tu, "test_unk_pred": yp_tu,
                              "test_unk_name": unk_names["test_unk"]})
                log.info(f"{tag} OSR(MSP) test AUROC={res['osr_msp_test']['auroc']:.4f} "
                         f"FPR95={res['osr_msp_test']['fpr95']:.4f}")
            save_json(res, mpath)
            np.savez_compressed(EXP_RESULT_DIR / f"{tag}_preds.npz", **preds)
            (CLS_REPORT_DIR / f"{tag}.txt").write_text(
                f"{tag}  best config {cfg}\n\nTEST\n" + classification_report_text(y["test"], yp_te, classes),
                encoding="utf-8")
            pd.DataFrame(mt["confusion_matrix"], index=classes, columns=classes).to_csv(CM_DIR / f"{tag}.csv")
            log.info(f"{tag} BEST {cfg}: test macroF1={mt['macro_f1']:.4f} acc={mt['accuracy']:.4f} "
                     f"inf={res['inference_ms_per_wafer']:.3f} ms/wafer size={size_mb:.1f}MB")
            # keep the fitted estimator of the best representation per model family
            prev = MODEL_DIR / f"{P}_{mname}.json"
            from utils import load_json
            if not prev.exists() or mv["macro_f1"] > load_json(prev)["val_macro_f1"]:
                joblib.dump({"model": est, "rep": rep, "scaler": prep[0] if rep == "hc" else None,
                             "pca": prep[1] if rep == "pca" else None, "classes": classes},
                            MODEL_DIR / f"{P}_{mname}.joblib", compress=3)
                save_json({"rep": rep, "val_macro_f1": mv["macro_f1"], "config": cfg}, prev)

    # ---------------- classical feature-space unknown detectors (open-set only) ----------------
    if P == "open7":
        out_csv = OSR_DIR / "conventional_feature_space_osr.csv"
        if not out_csv.exists() or args.force:
            from sklearn.covariance import LedoitWolf
            from sklearn.ensemble import IsolationForest
            from sklearn.neighbors import NearestNeighbors
            rows = []
            for rep in ("hc", "pca"):
                R = reps[rep]
                nn = NearestNeighbors(n_neighbors=10, n_jobs=8).fit(R["train"])
                knn = {k: nn.kneighbors(R[k])[0][:, -1] for k in ("val", "test", "test_unk")}
                mus = np.stack([R["train"][y["train"] == c].mean(0) for c in range(len(classes))])
                cov = LedoitWolf().fit(np.concatenate([R["train"][y["train"] == c] - mus[c]
                                                       for c in range(len(classes))]))
                prec = cov.precision_

                def maha(X):
                    d = np.stack([np.einsum("ij,jk,ik->i", X - m, prec, X - m) for m in mus], 1)
                    return d.min(1)
                mah = {k: maha(R[k]) for k in ("val", "test", "test_unk")}
                iso = IsolationForest(n_estimators=300, random_state=GLOBAL_SEED, n_jobs=8).fit(R["train"])
                isf = {k: -iso.score_samples(R[k]) for k in ("val", "test", "test_unk")}
                for name, sc in (("kNN distance (k=10)", knn), ("Mahalanobis (class-conditional)", mah),
                                 ("Isolation Forest", isf)):
                    om = osr_metrics(sc["test"], sc["test_unk"])
                    tm = threshold_metrics(sc["test"], sc["test_unk"], threshold_from_known_val(sc["val"]))
                    rows.append({"representation": rep, "detector": name, **{k: om[k] for k in
                                 ("auroc", "aupr_out", "aupr_in", "fpr95")},
                                 **{k: tm[k] for k in ("unknown_precision", "unknown_recall", "unknown_f1",
                                                       "known_false_rejection_rate")}})
                    np.savez_compressed(EXP_RESULT_DIR / f"conventional_open7_{rep}_{name.split()[0].lower()}_scores.npz",
                                        val=sc["val"], test=sc["test"], test_unk=sc["test_unk"])
                    log.info(f"feature-space OSR {rep} {name}: AUROC={om['auroc']:.4f} FPR95={om['fpr95']:.4f}")
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    # ---------------- summary table ----------------
    from utils import load_json
    recs = []
    for f in sorted(METRIC_DIR.glob(f"conventional_{P}_*.json")):
        r = load_json(f)
        row = {"model": r["model"], "representation": r["rep"], "best_config": str(r["best_config"]),
               "val_macro_f1": r["val"]["macro_f1"], "test_macro_f1": r["test"]["macro_f1"],
               "test_accuracy": r["test"]["accuracy"], "test_weighted_f1": r["test"]["weighted_f1"],
               "test_balanced_accuracy": r["test"]["balanced_accuracy"],
               "fit_seconds": r["fit_seconds"], "inference_ms_per_wafer": r["inference_ms_per_wafer"],
               "model_size_mb": r["model_size_mb"]}
        if P == "open7":
            row.update({"msp_auroc": r["osr_msp_test"]["auroc"], "msp_fpr95": r["osr_msp_test"]["fpr95"]})
        recs.append(row)
    pd.DataFrame(recs).sort_values("val_macro_f1", ascending=False).to_csv(
        RESULTS_DIR / f"conventional_{P}_summary.csv", index=False)
    log.info("done")


if __name__ == "__main__":
    main()
