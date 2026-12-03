"""Model architecture configuration for NEXUS-LLM."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters defining a decoder-only causal Transformer."""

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
        if self.activation != "gelu":
            raise ValueError(f"Unsupported activation: {self.activation}")
        if self.norm_type != "layernorm":
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")
        if self.positional_encoding != "learned":
            raise ValueError(f"Unsupported positional_encoding: {self.positional_encoding}")

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head (`d_model // n_heads`)."""
        return self.d_model // self.n_heads


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and ensure its root is a mapping."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_model_config(path: str | Path) -> ModelConfig:
    """Load and validate a ModelConfig from a YAML file."""
    return ModelConfig(**load_yaml_mapping(path))
