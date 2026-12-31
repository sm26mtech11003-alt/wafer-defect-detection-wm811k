"""Leakage-safe splits, fixed-size tensors, SSL pool and handcrafted features.

    python scripts/02_preprocess.py [--pool-size 150000]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_loader import RAW_ARCHIVE, RAW_INDEX, RawWaferStore, load_metadata  # noqa: E402
from preprocessing import (build_tensor_array, compute_features_parallel, dedupe_labelled,  # noqa: E402
                           feature_names, lot_components, stratified_group_split)
from utils import (CLASSES_ALL, DATA_PROCESSED, GLOBAL_SEED, IMG_SIZE, KNOWN_CLASSES, LOG_DIR,  # noqa: E402
                   SPLITS_DIR, UNKNOWN_CLASSES, get_logger, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-size", type=int, default=150_000)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    log = get_logger("preprocess", LOG_DIR / "02_preprocess.log")
    t0 = time.time()
    meta = load_metadata()
    meta["component"] = lot_components(meta, min_fail=10)
    log.info(f"Lot components: {meta['component'].nunique()} (from {meta['lotName'].nunique()} lots)")

    # ---------------- labelled set: dedupe + split ----------------
    lab = meta[meta["labelled"] & ~meta["corrupt"]].copy()
    lab_kept, dd = dedupe_labelled(lab)
    lab_kept = lab_kept.sort_values("wafer_id").reset_index(drop=True)
    log.info(f"Labelled {len(lab)} -> {len(lab_kept)} after de-duplication {dd}")
    split, sinfo = stratified_group_split(lab_kept)
    lab_kept["split"] = split
    lab_kept["row"] = np.arange(len(lab_kept))
    log.info(f"Split seed chosen on class balance only: {sinfo}")

    # leakage checks
    comp_splits = lab_kept.groupby("component")["split"].nunique()
    hash_splits = lab_kept.groupby("map_hash")["split"].nunique()
    lot_splits = lab_kept.groupby("lotName")["split"].nunique()
    checks = {"components_in_multiple_splits": int((comp_splits > 1).sum()),
              "lots_in_multiple_splits": int((lot_splits > 1).sum()),
              "identical_maps_in_multiple_splits": int((hash_splits > 1).sum())}
    log.info(f"Leakage checks: {checks}")
    assert all(v == 0 for v in checks.values()), checks

    counts = pd.crosstab(lab_kept["failureType"], lab_kept["split"]).reindex(CLASSES_ALL)[["train", "val", "test"]]
    log.info("Class counts per split:\n" + counts.to_string())
    cols = ["row", "wafer_id", "lotName", "component", "waferIndex", "failureType", "trianTestLabel", "split",
            "height", "width", "n_dies", "n_fail", "fail_ratio", "map_hash"]
    lab_kept[cols].to_csv(SPLITS_DIR / "labelled_split.csv", index=False)
    for s in ("train", "val", "test"):
        np.save(SPLITS_DIR / f"closed_{s}_idx.npy", lab_kept.index[lab_kept["split"] == s].values)
        known = lab_kept["failureType"].isin(KNOWN_CLASSES)
        np.save(SPLITS_DIR / f"open_{s}_known_idx.npy", lab_kept.index[(lab_kept["split"] == s) & known].values)
        np.save(SPLITS_DIR / f"open_{s}_unknown_idx.npy", lab_kept.index[(lab_kept["split"] == s) & ~known].values)

    # ---------------- unlabelled SSL pool ----------------
    evalc = set(lab_kept.loc[lab_kept["split"] != "train", "component"])
    evalh = set(lab_kept.loc[lab_kept["split"] != "train", "map_hash"])
    unl = meta[~meta["labelled"] & ~meta["corrupt"]]
    n_unl = len(unl)
    unl = unl[~unl["component"].isin(evalc)]
    n_after_comp = len(unl)
    unl = unl[~unl["map_hash"].isin(evalh)]
    n_after_hash = len(unl)
    unl = unl[~unl["map_hash"].duplicated(keep="first")]
    n_unique = len(unl)
    rng = np.random.default_rng(GLOBAL_SEED)
    pool_ids = np.sort(rng.choice(unl["wafer_id"].values, size=min(args.pool_size, len(unl)), replace=False))
    np.save(SPLITS_DIR / "ssl_pool_wafer_ids.npy", pool_ids)
    pinfo = {"n_unlabelled": n_unl, "after_excluding_eval_components": n_after_comp,
             "after_excluding_eval_hashes": n_after_hash, "after_dedup": n_unique, "pool_size": len(pool_ids)}
    log.info(f"SSL pool: {pinfo}")

    # ---------------- tensors ----------------
    store = RawWaferStore()
    t1 = time.time()
    arr = np.lib.format.open_memmap(DATA_PROCESSED / f"labelled_{IMG_SIZE}.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(lab_kept), 2, IMG_SIZE, IMG_SIZE))
    build_tensor_array(store, lab_kept["wafer_id"].values, IMG_SIZE, out=arr)
    arr.flush()
    del arr
    log.info(f"Labelled tensors written ({time.time() - t1:.1f}s)")
    t1 = time.time()
    arr = np.lib.format.open_memmap(DATA_PROCESSED / f"ssl_pool_{IMG_SIZE}.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(pool_ids), 2, IMG_SIZE, IMG_SIZE))
    build_tensor_array(store, pool_ids, IMG_SIZE, out=arr)
    arr.flush()
    del arr
    log.info(f"SSL-pool tensors written ({time.time() - t1:.1f}s)")

    # ---------------- handcrafted features ----------------
    t1 = time.time()
    feats = compute_features_parallel(lab_kept["wafer_id"].values, RAW_ARCHIVE, RAW_INDEX, n_jobs=args.n_jobs)
    np.save(DATA_PROCESSED / "features_handcrafted.npy", feats.astype(np.float32))
    save_json(feature_names(), DATA_PROCESSED / "feature_names.json")
    log.info(f"Handcrafted features {feats.shape} ({time.time() - t1:.1f}s); "
             f"non-finite={int((~np.isfinite(feats)).sum())}")

    summary = {"dedupe": dd, "split": sinfo, "leakage_checks": checks, "ssl_pool": pinfo,
               "n_labelled_after_dedupe": len(lab_kept),
               "class_counts": {c: counts.loc[c].to_dict() for c in CLASSES_ALL},
               "known_classes": KNOWN_CLASSES, "unknown_classes": UNKNOWN_CLASSES,
               "img_size": IMG_SIZE, "seconds": time.time() - t0}
    save_json(summary, SPLITS_DIR / "split_summary.json")
    log.info(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
