"""
hasl/training/model_parts.py

What is frozen and what is trained (Phase 4):

    drone (tier cut c):  patch embed + blocks 0 .. c-2   FROZEN (run under no_grad)
                         block c-1                        TRAINED  (each drone has its own copy)
    Base Station:        blocks c .. 9                    FROZEN   (but gradients flow THROUGH them
                                                                    back to the smashed data)
                         blocks 10, 11 + norm + head      TRAINED  (shared by all drones)
    head = new Linear(768 -> 16) for the 16 DOTA classes (seeded init), loss = BCEWithLogitsLoss.
"""

import copy

import torch
import torch.nn as nn

from hasl.models.split_vit import ServerViT
from hasl.models.vit import load_vit

NUM_CLASSES = 16


def base_model(cfg, fresh_copy=False):
    """Pretrained ViT-B/16 with a new seeded 16-class head, everything frozen."""
    m = copy.deepcopy(load_vit()) if fresh_copy else load_vit()
    torch.manual_seed(cfg["training"]["seed"])
    m.head = nn.Linear(m.head.in_features, NUM_CLASSES)
    for p in m.parameters():
        p.requires_grad = False
    return m


def server_prefixes(cfg):
    return tuple(f"blocks.{b}." for b in cfg["training"]["trainable_server_blocks"]) + ("norm.", "head.")


def setup_server(model, cfg, cuts):
    """Unfreeze server-trained parts; return ({cut: ServerViT}, AdamW optimizer)."""
    t = cfg["training"]
    blocks, other = [], []
    for name, p in model.named_parameters():
        if name.startswith(server_prefixes(cfg)):
            p.requires_grad = True
            (other if name.startswith(("norm.", "head.")) else blocks).append(p)
    opt = torch.optim.AdamW([{"params": blocks, "lr": t["lr_blocks"]}, {"params": other, "lr": t["lr_head"]}],
                            weight_decay=t["weight_decay"])
    servers = {c: ServerViT(c, model=model).train() for c in cuts}
    return servers, opt


def server_state(model, cfg):
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(server_prefixes(cfg))}


class DroneModel(nn.Module):
    """Drone half: frozen prefix (no_grad) + its own trainable block c-1."""

    def __init__(self, model, cut):
        super().__init__()
        if cut < 1:
            raise ValueError("cut must be >= 1 so the drone has a block to train")
        self.cut = cut
        self._m = [model]                                   # not registered: frozen, shared
        self.prefix = nn.Sequential(*list(model.blocks[:cut - 1]))
        self.block = model.blocks[cut - 1]
        for p in self.block.parameters():
            p.requires_grad = True

    def forward(self, x):
        m = self._m[0]
        with torch.no_grad():
            x = m.patch_embed(x)
            x = m._pos_embed(x)
            x = m.patch_drop(x)
            x = m.norm_pre(x)
            x = self.prefix(x)
        return self.block(x)


def setup_drone(model, cut, cfg, drop_unused=True):
    dm = DroneModel(model, cut).train()
    if drop_unused:                      # a drone process never needs blocks >= cut: free their RAM
        model.blocks = model.blocks[:cut]
        model.norm, model.head = nn.Identity(), nn.Identity()
    opt = torch.optim.AdamW(dm.block.parameters(), lr=cfg["training"]["lr_blocks"],
                            weight_decay=cfg["training"]["weight_decay"])
    return dm, opt


def drone_state(dm):
    return {f"blocks.{dm.cut - 1}.{k}": v.detach().clone() for k, v in dm.block.state_dict().items()}


def eval_model(cfg, server_sd, drone_sd):
    """Full ViT for one tier after training: pretrained weights + that drone's block + server parts."""
    m = base_model(cfg, fresh_copy=True)
    missing = set(server_sd) | set(drone_sd)
    sd = m.state_dict()
    sd.update(server_sd)
    sd.update(drone_sd)
    m.load_state_dict(sd)
    assert missing <= set(sd)
    return m.eval()
