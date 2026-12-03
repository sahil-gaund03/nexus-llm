"""Learning-rate warmup + cosine decay scheduler for NEXUS-LLM."""

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


def lr_multiplier(
    step: int,
    warmup_steps: int,
    max_steps: int,
    learning_rate: float,
    min_learning_rate: float,
) -> float:
    """Compute scalar LR multiplier in `[min_lr/lr, 1.0]` for the given optimizer step."""
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    min_ratio = min(1.0, max(0.0, min_learning_rate / learning_rate))

    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps

    if step >= max_steps or max_steps <= warmup_steps:
        return min_ratio

    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    learning_rate: float,
    min_learning_rate: float,
) -> LambdaLR:
    """Create a PyTorch LambdaLR scheduler compatible with checkpoint state_dict save/load."""
    return LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step=step,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            learning_rate=learning_rate,
            min_learning_rate=min_learning_rate,
        ),
    )
