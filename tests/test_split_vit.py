import pytest
import torch

from hasl.models.split_vit import ClientViT, ServerViT, create_clients
from hasl.models.vit import load_vit


@pytest.fixture(scope="module")
def x():
    torch.manual_seed(0)
    return torch.randn(1, 3, 224, 224)


@pytest.fixture(scope="module")
def full_logits(x):
    with torch.no_grad():
        return load_vit()(x)


def test_vit_is_cached():
    assert load_vit() is load_vit()


@pytest.mark.parametrize("cut", [0, 2, 4, 6, 12])
def test_split_equals_full_model(cut, x, full_logits):
    client, server = ClientViT(cut).eval(), ServerViT(cut).eval()
    with torch.no_grad():
        smashed = client(x)
        out = server(smashed)
    assert smashed.shape == (1, 197, 768)
    assert len(client.blocks) == cut and len(server.blocks) == 12 - cut
    assert torch.allclose(out, full_logits, atol=1e-5), (out - full_logits).abs().max()


def test_clients_share_weights():
    a, b = create_clients(2, cut=4)
    assert a.blocks[0] is b.blocks[0]


def test_bad_cut_rejected():
    with pytest.raises(ValueError):
        ClientViT(13)
