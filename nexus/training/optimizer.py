"""AdamW optimizer builder with decoupled weight decay for Transformer parameters."""

import torch
import torch.nn as nn


def build_adamw(
    model: nn.Module,
    learning_rate: float = 5e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Build AdamW separating matrix weights (decayed) from biases/norms (non-decayed).

    Deduplicates tied parameters by `data_ptr()` so shared weights are never registered twice.
    """
    decay_params: list[torch.Tensor] = []
    no_decay_params: list[torch.Tensor] = []
    seen_ptrs: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)

        # 2D+ tensors (Linear/Embedding weights) get weight decay; 1D norms/biases do not.
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas, eps=eps)
