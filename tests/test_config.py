from pathlib import Path

import pytest

from kntrans.config import Config, ModelConfig, estimate_params

CONFIGS = Path(__file__).parent.parent / "configs"


def test_all_configs_load():
    for p in CONFIGS.glob("*.yaml"):
        Config.from_yaml(p)


def test_small_param_budget():
    n = estimate_params(Config.from_yaml(CONFIGS / "small.yaml").model)
    assert 20e6 < n < 35e6


def test_tiny_smaller_than_small_smaller_than_base():
    sizes = [estimate_params(Config.from_yaml(CONFIGS / f"{n}.yaml").model) for n in ("tiny", "small", "base")]
    assert sizes == sorted(sizes)


def test_heads_must_divide_d_model():
    with pytest.raises(ValueError):
        ModelConfig(d_model=100, n_heads=3)
