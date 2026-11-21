"""
hasl/models/vit.py

Loads the pretrained timm ViT-B/16 (vit_base_patch16_224) ONCE per process.

Why cached: the old code called timm.create_model() separately in ClientViT,
ServerViT and once per client in multi_client.py. Each copy is ~330 MB, and
this laptop has only a few GB free. Now every client/server split shares the
same weights in memory.
"""

from functools import lru_cache

import timm


@lru_cache(maxsize=None)
def load_vit(name="vit_base_patch16_224", pretrained=True):
    """Return the shared, cached ViT in eval mode (do not modify its weights in place)."""
    model = timm.create_model(name, pretrained=pretrained)
    model.eval()
    return model


if __name__ == "__main__":
    print(load_vit())
