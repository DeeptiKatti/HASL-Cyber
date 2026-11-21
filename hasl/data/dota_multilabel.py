"""
hasl/data/dota_multilabel.py   (Phase 4)

Multi-label task on DOTA v1.5: for each image, WHICH of the 16 classes appear in it.

Label files are YOLO-OBB: one object per line, "class x1 y1 x2 y2 x3 y3 x4 y4" (normalised).
The target is a 16-dim multi-hot vector: target[c] = 1 if at least one object of class c is in the file.

Two kinds of images exist in BOTH train and val (checked: 4.5 % / 4.7 %):
  * tiles      "P0000_0_768.png"  : 1024x1024 crops of a large image (edge tiles are black-padded)
  * resized    "P0003_resized.png": the WHOLE original image scaled down to fit 1024 px, black-padded
They get identical preprocessing; subsets are stratified so both keep their proportion, and
metrics are also reported separately for each kind.
"""

import os

import numpy as np
from PIL import Image

from hasl.config import load_config

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_multihot(label_path, num_classes=16):
    y = np.zeros(num_classes, dtype=np.uint8)
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            c = int(parts[0])
            if not 0 <= c < num_classes:
                raise ValueError(f"class {c} out of range in {label_path}")
            y[c] = 1
    return y


def is_resized(name):
    return "_resized" in name


def list_split(cfg, split):
    img_dir, lab_dir = cfg["paths"][f"{split}_images"], cfg["paths"][f"{split}_labels"]
    names = sorted(n for n in os.listdir(img_dir) if n.lower().endswith(".png"))
    return [(os.path.join(img_dir, n), os.path.join(lab_dir, n[:-4] + ".txt"), n) for n in names]


def _stratified(items, n, rng):
    """Pick n items keeping the tiles / resized proportion of `items`."""
    res = [it for it in items if is_resized(it[2])]
    til = [it for it in items if not is_resized(it[2])]
    n_res = int(round(n * len(res) / len(items)))
    pick = [res[i] for i in rng.choice(len(res), n_res, replace=False)] + \
           [til[i] for i in rng.choice(len(til), n - n_res, replace=False)]
    order = rng.permutation(len(pick))
    return [pick[i] for i in order]


def make_subsets(cfg=None, n_drones=3):
    """Deterministic train shards (one per drone, disjoint) and val subset.
    Returns {"shards": [[(img, label, name), ...] per drone], "val": [...]}."""
    cfg = cfg or load_config()
    t = cfg["training"]
    rng = np.random.default_rng(t["seed"])
    train = _stratified(list_split(cfg, "train"), t["n_train"], rng)
    val = _stratified(list_split(cfg, "val"), t["n_val"], rng)
    # deal round-robin so every shard gets the same tiles / resized mix
    res = [it for it in train if is_resized(it[2])]
    til = [it for it in train if not is_resized(it[2])]
    shards = [[] for _ in range(n_drones)]
    for i, it in enumerate(res + til):
        shards[i % n_drones].append(it)
    return {"shards": shards, "val": val}


def load_uint8(path, size=224):
    """Same resize as hasl.data.preprocess (PIL bilinear to 224x224), kept as uint8 to save RAM."""
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_tensor_batch(arr_uint8):
    """(B, 224, 224, 3) uint8 -> normalised float32 (B, 3, 224, 224), identical to hasl.data.preprocess."""
    import torch
    x = arr_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
