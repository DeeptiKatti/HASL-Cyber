"""
hasl/models/split_vit.py

Split of the real timm ViT-B/16 into a drone part and a Base Station part.
Merges the old models/client_model.py, models/server_model.py and
models/multi_client.py, and makes the cut point a parameter.

    image [B,3,224,224]
      -> ClientViT(cut): patch embedding + CLS + position embedding + blocks[0:cut]
      -> smashed data [B, 197, 768]          (sent over the network)
      -> ServerViT(cut): blocks[cut:12] + final norm + head on CLS token
      -> logits [B, 1000]

Tiers (configs/default.yaml): Weak cut=2, Medium cut=4, Strong cut=6.
The old code was fixed at cut=6.

For any cut, ServerViT(cut)(ClientViT(cut)(x)) equals the full ViT output
(checked in tests/test_split_vit.py).

Both parts reference the SAME cached modules from load_vit(); nothing is copied.
"""

import torch.nn as nn

from hasl.models.vit import load_vit


def _check_cut(cut, model):
    n = len(model.blocks)
    if not 0 <= cut <= n:
        raise ValueError(f"cut must be in [0, {n}], got {cut}")


class ClientViT(nn.Module):
    """Drone side: embeddings + the first `cut` transformer blocks."""

    def __init__(self, cut=6, model=None):
        super().__init__()
        model = model if model is not None else load_vit()
        _check_cut(cut, model)
        self.cut = cut
        self.patch_embed = model.patch_embed
        self.cls_token = model.cls_token
        self.pos_embed = model.pos_embed
        self.pos_drop = model.pos_drop
        self.norm_pre = model.norm_pre          # Identity for ViT-B/16, kept for exactness
        self.blocks = nn.Sequential(*list(model.blocks[:cut]))
        self._vit = [model]                     # list => not registered as a submodule

    def forward(self, x):
        x = self.patch_embed(x)
        x = self._vit[0]._pos_embed(x)          # timm: adds CLS token + position embedding + dropout
        x = self._vit[0].patch_drop(x)          # Identity in eval mode
        x = self.norm_pre(x)
        return self.blocks(x)


class ServerViT(nn.Module):
    """Base Station side: blocks[cut:] + final norm + classification head (CLS token)."""

    def __init__(self, cut=6, model=None):
        super().__init__()
        model = model if model is not None else load_vit()
        _check_cut(cut, model)
        self.cut = cut
        self.blocks = nn.Sequential(*list(model.blocks[cut:]))
        self.norm = model.norm
        self.head = model.head

    def forward(self, x):
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])


def create_clients(num_clients, cut=6):
    """Create `num_clients` drone-side models (sharing one set of cached weights)."""
    return [ClientViT(cut=cut) for _ in range(num_clients)]
