"""
hasl/config.py

Loads configs/default.yaml (the single source of truth) and resolves
relative paths against the HASL project root, so code works no matter
which folder it is started from.

Usage:
    from hasl.config import load_config
    cfg = load_config()
    cfg["paths"]["train_images"]      # absolute path
"""

import copy
import os
from functools import lru_cache

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "default.yaml")

# Keys under `paths` that live inside the dataset root rather than the project root.
_DATASET_SUBPATHS = ("train_images", "val_images", "test_images", "train_labels", "val_labels")


@lru_cache(maxsize=None)
def _load_cached(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    paths["project_root"] = PROJECT_ROOT
    paths["dataset_root"] = os.path.join(PROJECT_ROOT, paths["dataset_root"])
    for key, value in list(paths.items()):
        if key in ("project_root", "dataset_root"):
            continue
        base = paths["dataset_root"] if key in _DATASET_SUBPATHS else PROJECT_ROOT
        paths[key] = os.path.normpath(os.path.join(base, value))
    paths["dataset_root"] = os.path.normpath(paths["dataset_root"])
    return cfg


def load_config(path=DEFAULT_CONFIG):
    """Return a fresh copy of the config dict (safe to modify)."""
    return copy.deepcopy(_load_cached(os.path.abspath(path)))


def ensure_output_dirs(cfg):
    """Create outputs/, logs/, figures/, tensors/, compression/ if missing."""
    for key in ("outputs", "logs", "figures", "tensors", "compression"):
        os.makedirs(cfg["paths"][key], exist_ok=True)


def battery_capacity_j(tier_cfg):
    """MODELED: battery energy in Joules = mAh/1000 * 3600 s/h * V."""
    return tier_cfg["battery_mah"] / 1000.0 * 3600.0 * tier_cfg["battery_v"]
