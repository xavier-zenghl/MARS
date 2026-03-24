import pytest

from mars.utils.config import load_config


def test_load_default_config():
    cfg = load_config("configs/default.yaml")
    assert cfg["model"]["d_model"] == 256
    assert cfg["model"]["nhead"] == 4
    assert cfg["data"]["num_points"] == 4096
    assert cfg["data"]["image_size"] == 600


def test_config_merge():
    cfg = load_config("configs/default.yaml", overrides=["model.d_model=512"])
    assert cfg["model"]["d_model"] == 512
