"""Typed configuration loaders and validators for NEXUS-LLM."""

from dataclasses import dataclass
from pathlib import Path

from nexus.model.config import ModelConfig, load_model_config, load_yaml_mapping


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


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and validate a TrainingConfig from a YAML file."""
    return TrainingConfig(**load_yaml_mapping(path))


__all__ = ["ModelConfig", "TrainingConfig", "load_model_config", "load_training_config"]
