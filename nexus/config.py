"""Typed configuration loaders and validators for NEXUS-LLM."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters defining a decoder-only Transformer architecture."""

    name: str
    status: str
    vocab_size: int
    context_length: int
    n_layers: int
    n_heads: int
    d_model: int
    d_ff: int
    dropout: float = 0.1
    activation: str = "gelu"
    norm_type: str = "layernorm"
    positional_encoding: str = "learned"
    bias: bool = True
    weight_tying: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.context_length <= 0:
            raise ValueError(f"context_length must be positive, got {self.context_length}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and logging/checkpoint settings for a training run."""

    run_name: str
    status: str
    seed: int
    device: str
    precision: str
    batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    learning_rate: float
    min_learning_rate: float
    weight_decay: float
    warmup_steps: int
    grad_clip: float
    log_interval: int
    eval_interval: int
    checkpoint_interval: int
    checkpoint_retention: int

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("batch_size and gradient_accumulation_steps must be positive")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")
        if self.learning_rate <= 0.0 or self.min_learning_rate < 0.0:
            raise ValueError("learning_rate must be > 0 and min_learning_rate >= 0")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_model_config(path: str | Path) -> ModelConfig:
    """Load and validate a ModelConfig from a YAML file."""
    return ModelConfig(**_load_yaml(path))


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and validate a TrainingConfig from a YAML file."""
    return TrainingConfig(**_load_yaml(path))
