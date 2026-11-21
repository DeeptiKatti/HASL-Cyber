import os

import pytest

from hasl.config import load_config


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def tmp_cfg(tmp_path):
    """Config whose output folders point into a temporary directory (keeps outputs/ clean)."""
    c = load_config()
    for key in ("outputs", "logs", "figures", "tensors", "compression"):
        c["paths"][key] = str(tmp_path / key)
        os.makedirs(c["paths"][key], exist_ok=True)
    return c
