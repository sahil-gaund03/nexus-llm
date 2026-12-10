"""Milestone 1 smoke tests for repository layout and YAML configuration validation."""

from pathlib import Path

import pytest

from nexus import __version__
from nexus.config import ModelConfig, load_model_config, load_training_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_package_version() -> None:
    assert isinstance(__version__, str) and len(__version__) > 0


@pytest.mark.parametrize(
    "filename",
    ["model_nexus_5m.yaml", "model_nexus_20m.yaml"],
)
def test_model_configs_valid(filename: str) -> None:
    cfg = load_model_config(REPO_ROOT / "configs" / filename)
    assert cfg.d_model % cfg.n_heads == 0
    assert cfg.vocab_size > 0
    assert cfg.context_length > 0


@pytest.mark.parametrize(
    "filename",
    [
        "training_smoke.yaml",
        "training_pilot.yaml",
        "training_main.yaml",
        "training_main_v2.yaml",
        "training_20m_pilot.yaml",
        "training_20m_main.yaml",
        "training_20m_sft.yaml",
        "training_20m_sft_v3.yaml",
    ],
)
def test_training_configs_valid(filename: str) -> None:
    cfg = load_training_config(REPO_ROOT / "configs" / filename)
    assert cfg.max_steps > 0
    assert cfg.batch_size > 0
    assert cfg.learning_rate > 0


def test_invalid_head_divisibility_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(
            name="bad",
            status="test",
            vocab_size=100,
            context_length=32,
            n_layers=2,
            n_heads=3,
            d_model=64,
            d_ff=128,
        )


def test_expected_directories_exist() -> None:
    for rel in ["configs", "docs", "data", "tokenizer", "nexus", "scripts", "tests", "experiments"]:
        assert (REPO_ROOT / rel).is_dir()
