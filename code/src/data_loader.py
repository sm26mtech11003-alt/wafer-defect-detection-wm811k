"""Safe loading and conversion of the WM-811K dataset (LSWMD.pkl).

Why a custom loader?
--------------------
* LSWMD.pkl is a pandas DataFrame pickled by a very old pandas (0.x) release.  Modern pandas
  (3.x) no longer understands that internal block layout.
* A pickle can execute arbitrary code on load.  The file is downloaded from the internet, so we
  never call ``pickle.load``/``pd.read_pickle`` on it directly.  ``RestrictedUnpickler`` only
  resolves an explicit allow-list of numpy reconstruction helpers; every pandas class is
  replaced by an inert ``_Stub`` that simply records its pickled state.  The DataFrame columns
  are then rebuilt manually from the recorded BlockManager state.

Converted artefacts (written once by ``scripts/01_convert_dataset.py``)
--------------------------------------------------------------------
* ``data/processed/metadata.parquet`` - one row per wafer (shape, die counts, label, lot, hash...)
* ``data/processed/wafer_maps_raw.u8`` - all wafer maps concatenated (uint8: 0 bg, 1 pass, 2 fail)
* ``data/processed/wafer_maps_index.npz`` - offsets / heights / widths into the raw archive
"""
from __future__ import annotations

import copyreg
import hashlib
import io
import pickle
from pathlib import Path

import numpy as np

try:  # numpy >= 2
    from numpy._core.multiarray import _reconstruct as _np_reconstruct
    from numpy._core.multiarray import scalar as _np_scalar
except ImportError:  # pragma: no cover - numpy 1.x
    from numpy.core.multiarray import _reconstruct as _np_reconstruct
    from numpy.core.multiarray import scalar as _np_scalar

from utils import DATA_PROCESSED


# --------------------------------------------------------------------------------------
# Restricted unpickler
# --------------------------------------------------------------------------------------
class _Stub:
    """Inert stand-in for a pandas object. Records constructor args and pickled state only."""

    stub_name = "?"

    def __new__(cls, *args, **kwargs):
        obj = object.__new__(cls)
        obj.args = args
        obj.state = None
        return obj

    def __init__(self, *args, **kwargs):  # never runs foreign code
        pass

    def __setstate__(self, state):
        self.state = state

    def __repr__(self):
        return f"<Stub {self.stub_name}>"


class _StubIndex(_Stub):
    pass


def _stub_new_index(cls, d=None):
    """Replacement for pandas' ``_new_Index(cls, d)`` helper."""
    obj = _StubIndex()
    obj.stub_name = getattr(cls, "stub_name", str(cls))
    obj.state = d
    return obj


_SAFE_BUILTINS = {"object", "list", "dict", "tuple", "set", "frozenset", "slice", "range",
                  "str", "bytes", "bytearray", "int", "float", "complex", "bool", "NoneType"}


class RestrictedUnpickler(pickle.Unpickler):
    """Allow-list unpickler: numpy arrays/dtypes/scalars + inert pandas stubs only."""

    _stub_cache: dict = {}

    def find_class(self, module: str, name: str):
        # numpy reconstruction helpers (pure data, no side effects)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            if name == "_reconstruct":
                return _np_reconstruct
            if name == "scalar":
                return _np_scalar
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("copy_reg", "copyreg") and name == "_reconstructor":
            return copyreg._reconstructor
        if module in ("__builtin__", "builtins") and name in _SAFE_BUILTINS:
            import builtins
            return getattr(builtins, name)
        # pandas: never import real pandas code from the pickle - use inert stubs
        if module.startswith("pandas"):
            if name == "_new_Index":
                return _stub_new_index
            key = (module, name)
            if key not in self._stub_cache:
                self._stub_cache[key] = type(name, (_Stub,), {"stub_name": f"{module}.{name}"})
            return self._stub_cache[key]
        raise pickle.UnpicklingError(f"Forbidden global in pickle: {module}.{name}")


def _index_values(ix) -> np.ndarray:
    """Recover the values of a (stub) pandas Index."""
    if isinstance(ix, np.ndarray):
        return ix
    st = ix.state
    if isinstance(st, dict):
        if "data" in st:
            return np.asarray(st["data"])
        if {"start", "stop"} <= set(st):  # RangeIndex
            return np.arange(st["start"], st["stop"], st.get("step", 1) or 1)
    if isinstance(st, tuple):  # very old Index pickles: (data, ...)
        for item in st:
            if isinstance(item, np.ndarray):
                return item
    raise ValueError(f"Cannot decode index state: {type(st)}")


def load_lswmd_columns(pkl_path: str | Path) -> dict[str, np.ndarray]:
    """Load LSWMD.pkl safely and return {column_name: 1-D numpy array}."""
    with open(pkl_path, "rb") as fh:
        obj = RestrictedUnpickler(io.BufferedReader(fh, buffer_size=1 << 24), encoding="latin1").load()

    state = obj.state
    mgr = state["_data"] if isinstance(state, dict) else state
    mstate = mgr.state
    if isinstance(mstate, tuple) and len(mstate) >= 4 and isinstance(mstate[3], dict) and "0.14.1" in mstate[3]:
        ex = mstate[3]["0.14.1"]
        axes = ex["axes"]
        blocks = [(b["values"], b["mgr_locs"]) for b in ex["blocks"]]
        items = _index_values(axes[0])
        n_rows = len(_index_values(axes[1]))
        columns: dict[str, np.ndarray] = {}
        for values, locs in blocks:
            if isinstance(locs, slice):
                locs = np.arange(*locs.indices(len(items)))
            locs = np.atleast_1d(np.asarray(locs))
            values = np.asarray(values)
            if values.ndim == 1:
                values = values[None, :]
            for j, loc in enumerate(locs):
                columns[str(items[loc])] = values[j]
    elif isinstance(mstate, tuple) and len(mstate) == 3:  # 0.13 style
        axes, block_values, block_items = mstate
        n_rows = len(_index_values(axes[1]))
        columns = {}
        for values, its in zip(block_values, block_items):
            names = _index_values(its)
            for j, nm in enumerate(names):
                columns[str(nm)] = np.asarray(values)[j]
    else:
        raise ValueError("Unrecognised BlockManager pickle layout")
    for k, v in columns.items():
        assert len(v) == n_rows, (k, len(v), n_rows)
    return columns


# --------------------------------------------------------------------------------------
# Field decoding helpers
# --------------------------------------------------------------------------------------
def decode_label(x) -> str | None:
    """failureType / trianTestLabel entries are arrays like [['none']] or empty arrays."""
    if x is None:
        return None
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, (str, bytes)):
        s = x.decode() if isinstance(x, bytes) else x
        return s if s else None
    arr = np.asarray(x)
    if arr.size == 0:
        return None
    v = arr.ravel()[0]
    if isinstance(v, bytes):
        v = v.decode()
    return str(v)


def wafer_hash(wm: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(np.asarray(wm.shape, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(wm, dtype=np.uint8).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Access to the converted raw archive
# --------------------------------------------------------------------------------------
RAW_ARCHIVE = DATA_PROCESSED / "wafer_maps_raw.u8"
RAW_INDEX = DATA_PROCESSED / "wafer_maps_index.npz"
# NOTE: parquet is not used because Windows Application Control blocks pyarrow's parquet DLL on
# this machine; a gzip-compressed CSV is portable and transparent.
METADATA = DATA_PROCESSED / "metadata.csv.gz"


class RawWaferStore:
    """Random access to the original (variable-size) wafer maps via a read-only memmap."""

    def __init__(self, archive: Path = RAW_ARCHIVE, index: Path = RAW_INDEX):
        idx = np.load(index)
        self.offsets = idx["offsets"]
        self.heights = idx["heights"]
        self.widths = idx["widths"]
        self.mm = np.memmap(archive, dtype=np.uint8, mode="r")

    def __len__(self):
        return len(self.offsets)

    def get(self, i: int) -> np.ndarray:
        o, h, w = int(self.offsets[i]), int(self.heights[i]), int(self.widths[i])
        return np.asarray(self.mm[o:o + h * w]).reshape(h, w)

    def __getitem__(self, i):
        return self.get(i)


META_DTYPES = {"lotName": "string", "failureType": "string", "trianTestLabel": "string",
               "map_hash": "string", "wafer_id": "int32", "height": "int32", "width": "int32",
               "n_bg": "int32", "n_pass": "int32", "n_fail": "int32", "n_dies": "int32",
               "waferIndex": "float32", "dieSize": "float32", "fail_ratio": "float32",
               "corrupt": "bool", "labelled": "bool"}


def load_metadata():
    import pandas as pd
    return pd.read_csv(METADATA, dtype=META_DTYPES, keep_default_na=False, na_values={
        "failureType": [""], "trianTestLabel": [""], "fail_ratio": [""]})
