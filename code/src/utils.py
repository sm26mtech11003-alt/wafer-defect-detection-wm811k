"""Shared utilities: project paths, class definitions, seeding, logging, I/O helpers.

Every other module imports its paths and class lists from here so that the whole
pipeline uses a single source of truth.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
FIG_DIR = ROOT / "figures"
EXP_DIR = ROOT / "experiments"
CONFIG_DIR = EXP_DIR / "configurations"
LOG_DIR = EXP_DIR / "logs"
METRIC_DIR = EXP_DIR / "metrics"
EXP_RESULT_DIR = EXP_DIR / "results"
CKPT_DIR = ROOT / "models" / "checkpoints"
FINAL_MODEL_DIR = ROOT / "models" / "final_models"
RESULTS_DIR = ROOT / "results"
CLS_REPORT_DIR = RESULTS_DIR / "classification_reports"
CM_DIR = RESULTS_DIR / "confusion_matrices"
OSR_DIR = RESULTS_DIR / "unknown_detection_results"

for _d in (DATA_PROCESSED, SPLITS_DIR, FIG_DIR, CONFIG_DIR, LOG_DIR, METRIC_DIR, EXP_RESULT_DIR,
           CKPT_DIR, FINAL_MODEL_DIR, CLS_REPORT_DIR, CM_DIR, OSR_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# Class definitions (WM-811K failure types)
# --------------------------------------------------------------------------------------
# Canonical order for the 9 labelled categories of WM-811K.
CLASSES_ALL = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
DISPLAY = {"none": "Normal", "Center": "Center", "Donut": "Donut", "Edge-Loc": "Edge-Loc",
           "Edge-Ring": "Edge-Ring", "Loc": "Loc", "Near-full": "Near-full", "Random": "Random",
           "Scratch": "Scratch"}
# Open-set protocol (see Section II-A of the report): Donut and Scratch are held out as unknown defect types.
UNKNOWN_CLASSES = ["Donut", "Scratch"]
KNOWN_CLASSES = [c for c in CLASSES_ALL if c not in UNKNOWN_CLASSES]

GLOBAL_SEED = 42
TRAIN_SEEDS = [0, 1, 2]
IMG_SIZE = 64


def display_names(classes):
    return [DISPLAY.get(c, c) for c in classes]


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Logging / timing
# --------------------------------------------------------------------------------------
def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


@contextmanager
def timer(store: dict | None = None, key: str = "seconds"):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if store is not None:
        store[key] = dt


# --------------------------------------------------------------------------------------
# JSON helpers (numpy aware)
# --------------------------------------------------------------------------------------
class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, cls=_NpEncoder)


def load_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "numpy": np.__version__}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    return info


def file_size_mb(path: str | Path) -> float:
    return os.path.getsize(path) / 2 ** 20
