"""One-time conversion of LSWMD.pkl into safe, memory-mappable artefacts.

Run (isolated mode, the pickle is untrusted input):
    python -I scripts/01_convert_dataset.py --pkl data/raw/LSWMD.pkl
"""
import argparse
import gc
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_loader import (METADATA, RAW_ARCHIVE, RAW_INDEX, RestrictedUnpickler,  # noqa: E402
                         decode_label, load_lswmd_columns, wafer_hash)
from utils import DATA_PROCESSED, DATA_RAW, LOG_DIR, get_logger, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=str(DATA_RAW / "LSWMD.pkl"))
    args = ap.parse_args()
    log = get_logger("convert", LOG_DIR / "01_convert_dataset.log")
    t0 = time.time()
    log.info(f"Loading {args.pkl} with RestrictedUnpickler ...")
    cols = load_lswmd_columns(args.pkl)
    t_load = time.time() - t0
    log.info(f"Loaded in {t_load:.1f}s; columns: {list(cols)}")
    stubs = sorted(v.stub_name for v in RestrictedUnpickler._stub_cache.values())
    log.info(f"pandas classes referenced by the pickle (replaced by stubs): {stubs}")

    col_info = {}
    for k, v in cols.items():
        ex = v[0]
        col_info[k] = {"array_dtype": str(v.dtype), "element_type": type(ex).__name__,
                       "example": repr(ex)[:120] if k != "waferMap" else f"ndarray shape={np.shape(ex)} dtype={getattr(ex, 'dtype', None)}"}
    log.info(f"Column info: {col_info}")

    wm_col = cols["waferMap"]
    n = len(wm_col)
    heights = np.zeros(n, np.int32)
    widths = np.zeros(n, np.int32)
    n_bg = np.zeros(n, np.int32)
    n_pass = np.zeros(n, np.int32)
    n_fail = np.zeros(n, np.int32)
    bad_values = np.zeros(n, bool)
    not_2d = np.zeros(n, bool)
    dtype_counter = Counter()

    # pass 1: validation + statistics
    for i in range(n):
        a = wm_col[i]
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            not_2d[i] = True
            continue
        dtype_counter[str(a.dtype)] += 1
        heights[i], widths[i] = a.shape
        if a.size == 0:
            not_2d[i] = True
            continue
        mn, mx = a.min(), a.max()
        if mn < 0 or mx > 2 or (a.dtype.kind == "f" and not np.all(np.mod(a, 1) == 0)):
            bad_values[i] = True
        cnt = np.bincount(np.clip(a.ravel().astype(np.int64), 0, 3), minlength=4)
        n_bg[i], n_pass[i], n_fail[i] = cnt[0], cnt[1], cnt[2]
    log.info(f"Pass 1 done ({time.time() - t0:.1f}s). dtypes={dict(dtype_counter)}; "
             f"non-2D/empty={not_2d.sum()}, unexpected values={bad_values.sum()}")

    # pass 2: write the raw archive + exact-duplicate hashes
    sizes = heights.astype(np.int64) * widths.astype(np.int64)
    offsets = np.zeros(n, np.int64)
    offsets[1:] = np.cumsum(sizes)[:-1]
    total = int(sizes.sum())
    mm = np.memmap(RAW_ARCHIVE, dtype=np.uint8, mode="w+", shape=(total,))
    hashes = np.empty(n, dtype=object)
    for i in range(n):
        if not_2d[i]:
            hashes[i] = ""
            continue
        a = np.clip(wm_col[i], 0, 2).astype(np.uint8)
        mm[offsets[i]:offsets[i] + sizes[i]] = a.ravel()
        hashes[i] = wafer_hash(a)
    mm.flush()
    del mm
    np.savez(RAW_INDEX, offsets=offsets, heights=heights, widths=widths)
    log.info(f"Raw archive written: {total / 2**20:.1f} MiB ({time.time() - t0:.1f}s)")

    failure = [decode_label(x) for x in cols["failureType"]]
    ttl_key = "trianTestLabel" if "trianTestLabel" in cols else "trainTestLabel"
    ttl = [decode_label(x) for x in cols[ttl_key]]
    lot = [x.decode() if isinstance(x, bytes) else str(x) for x in cols["lotName"]]
    meta = pd.DataFrame({
        "wafer_id": np.arange(n, dtype=np.int32),
        "lotName": pd.Series(lot, dtype="string"),
        "waferIndex": np.asarray(cols["waferIndex"], dtype=np.float32),
        "dieSize": np.asarray(cols["dieSize"], dtype=np.float32),
        "height": heights, "width": widths,
        "n_bg": n_bg, "n_pass": n_pass, "n_fail": n_fail,
        "failureType": pd.Series(failure, dtype="string"),
        "trianTestLabel": pd.Series(ttl, dtype="string"),
        "map_hash": pd.Series(hashes, dtype="string"),
        "corrupt": not_2d | bad_values,
    })
    meta["n_dies"] = meta["n_pass"] + meta["n_fail"]
    meta["fail_ratio"] = np.where(meta["n_dies"] > 0, meta["n_fail"] / meta["n_dies"].clip(lower=1), np.nan)
    meta["labelled"] = meta["failureType"].notna()
    meta.to_csv(METADATA, index=False, compression="gzip")
    log.info(f"Metadata written: {METADATA} ({len(meta)} rows)")

    summary = {
        "source_file": str(args.pkl), "n_wafers": n, "columns": list(cols), "column_info": col_info,
        "pickle_pandas_classes_stubbed": stubs, "wafer_dtypes": dict(dtype_counter),
        "n_non2d_or_empty": int(not_2d.sum()), "n_unexpected_values": int(bad_values.sum()),
        "raw_archive_MiB": total / 2 ** 20, "load_seconds": t_load, "total_seconds": time.time() - t0,
        "n_labelled": int(meta["labelled"].sum()),
        "failureType_counts": {str(k): int(v) for k, v in meta["failureType"].value_counts(dropna=False).items()},
        "trianTestLabel_counts": {str(k): int(v) for k, v in meta["trianTestLabel"].value_counts(dropna=False).items()},
    }
    save_json(summary, DATA_PROCESSED / "conversion_summary.json")
    log.info(f"Done in {time.time() - t0:.1f}s")
    del cols, wm_col
    gc.collect()


if __name__ == "__main__":
    main()
