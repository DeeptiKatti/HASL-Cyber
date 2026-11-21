import os
import py_compile

import pytest
import torch

from hasl.config import PROJECT_ROOT, battery_capacity_j
from hasl.data.dataloader import make_loader
from hasl.data.dataset import DOTADataset
from hasl.data.preprocess import transform


def test_paths_resolve_from_config(cfg):
    for key in ("dataset_root", "train_images", "val_images", "train_labels", "val_labels"):
        assert os.path.isdir(cfg["paths"][key]), cfg["paths"][key]
    assert cfg["paths"]["logs"].startswith(PROJECT_ROOT)


def test_battery_capacity_joules(cfg):
    # mAh/1000 * 3600 * V
    assert battery_capacity_j(cfg["tiers"]["Weak"]) == pytest.approx(39_960)
    assert battery_capacity_j(cfg["tiers"]["Medium"]) == pytest.approx(69_300)
    assert battery_capacity_j(cfg["tiers"]["Strong"]) == pytest.approx(273_600)


def test_numeric_parameters_are_numbers(cfg):
    """YAML 1.1 reads e.g. 6.0e6 (no exponent sign) as a STRING; catch that for every numeric setting."""
    def walk(d, path=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from walk(v, f"{path}{k}.")
            else:
                yield f"{path}{k}", v
    numeric_sections = ("radio", "routing", "tiers", "scheduler", "async", "swarm", "compression")
    for key, v in walk({k: cfg[k] for k in numeric_sections}):
        if isinstance(v, str):
            assert key in ("routing.fitness", "compression.subsampling", "compression.tile"), f"{key} = {v!r} is a string"


def test_tier_blocks(cfg):
    assert [cfg["tiers"][t]["vit_blocks"] for t in ("Weak", "Medium", "Strong")] == [2, 4, 6]


def test_dataset_counts_and_item(cfg):
    ds = DOTADataset(cfg["paths"]["val_images"], transform=transform)
    assert len(ds) == 3360
    img, name = ds[0]
    assert img.shape == (3, 224, 224)
    assert name.endswith(".png")


def test_make_loader_batch(cfg):
    images, names = next(iter(make_loader("val", cfg, batch_size=2, shuffle=False)))
    assert images.shape == (2, 3, 224, 224)
    assert images.dtype == torch.float32
    assert len(names) == 2


def test_all_project_files_compile():
    """Catches errors like the old 'return outside function' and IndentationError."""
    for folder in ("hasl", "experiments", "tests"):
        for root, _, files in os.walk(os.path.join(PROJECT_ROOT, folder)):
            for f in files:
                if f.endswith(".py"):
                    py_compile.compile(os.path.join(root, f), doraise=True)
