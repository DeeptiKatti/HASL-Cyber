"""
hasl/data/dataloader.py

Creates PyTorch DataLoader objects for DOTA v1.5.

Fixes vs the old src/dataloader.py:
  * whole file was indented by 4 spaces  -> IndentationError on import
  * passed image_dir=..., but DOTADataset expects image_path=...  -> TypeError
  * hard-coded relative path ("../dataset/...") that only worked from src/
  * built the loader at import time (slow, and crashed if the path was wrong)
Now the path comes from configs/default.yaml and the loader is built on request.
"""

from torch.utils.data import DataLoader

from hasl.config import load_config
from hasl.data.dataset import DOTADataset
from hasl.data.preprocess import transform

_SPLIT_KEYS = {"train": "train_images", "val": "val_images", "test": "test_images"}


def make_loader(split="train", cfg=None, batch_size=None, shuffle=None):
    """Return a DataLoader over the DOTA images of `split` ("train" | "val" | "test")."""
    cfg = cfg or load_config()
    image_dir = cfg["paths"][_SPLIT_KEYS[split]]
    dataset = DOTADataset(image_path=image_dir, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg["data"]["batch_size"],
        shuffle=(split == "train") if shuffle is None else shuffle,
        num_workers=cfg["data"]["num_workers"],
    )
