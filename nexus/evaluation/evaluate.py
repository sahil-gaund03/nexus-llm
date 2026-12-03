"""Held-out validation evaluation for NEXUS-LLM."""

from typing import Any

import torch
from torch.utils.data import DataLoader

from nexus.evaluation.perplexity import compute_perplexity


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Evaluate token-weighted mean cross-entropy loss and perplexity on validation batches."""
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    num_batches = 0

    try:
        for batch_idx, (input_ids, targets) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            _, loss = model(input_ids, targets=targets, ignore_index=ignore_index)
            if loss is None:
                continue

            valid_tokens = int((targets != ignore_index).sum().item())
            if valid_tokens == 0:
                continue

            total_nll += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens
            num_batches += 1
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        return {
            "val_loss": float("nan"),
            "perplexity": None,
            "num_tokens": 0,
            "num_batches": 0,
        }

    mean_loss = total_nll / total_tokens
    return {
        "val_loss": mean_loss,
        "perplexity": compute_perplexity(mean_loss),
        "num_tokens": total_tokens,
        "num_batches": num_batches,
    }
