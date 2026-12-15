"""Held-out validation evaluation, per-source SFT breakdown, and benchmark helpers."""

from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from nexus.evaluation.perplexity import compute_perplexity

STAGE1_CONTINUATION_PROMPTS: list[str] = [
    "Photosynthesis is",
    "A computer network is",
    "The water cycle",
    "In mathematics, a prime number",
    "A simple explanation of gravity:",
    "An algorithm is",
]

SFT_QA_PROMPTS: list[str] = [
    "Explain the water cycle.",
    "Why does ice float on liquid water?",
    "What is the role of DNA in cells?",
    "What is the Pythagorean theorem?",
    "Explain how to find the greatest common divisor of 12 and 18.",
    "Solve for x: 2x + 5 = 15.",
    "Explain the difference between RAM and storage.",
    "How does binary search work?",
    "If a car travels 60 km per hour for 2.5 hours, how far does it go?",
    "Why does a plant die if placed in a dark closet for weeks?",
]

QUALITATIVE_PROMPTS: list[str] = STAGE1_CONTINUATION_PROMPTS + SFT_QA_PROMPTS


def distinct_ngram_ratio(token_ids: list[int], n: int = 2) -> float:
    """Compute unique n-gram ratio in `[0, 1]`."""
    if len(token_ids) < n or n <= 0:
        return 1.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return round(len(set(grams)) / len(grams), 4)


def repeat_ngram_rate(token_ids: list[int], n: int = 4) -> float:
    """Compute fraction of repeated n-grams (`0.0` means zero n-gram loops)."""
    if len(token_ids) < n or n <= 0:
        return 0.0
    total = len(token_ids) - n + 1
    grams = [tuple(token_ids[i : i + n]) for i in range(total)]
    return round(1.0 - (len(set(grams)) / total), 4)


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
    num_examples = 0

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
            num_examples += int(input_ids.size(0))
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        return {
            "val_loss": float("nan"),
            "perplexity": None,
            "num_tokens": 0,
            "num_batches": 0,
            "num_examples": 0,
            "batch_size": getattr(dataloader, "batch_size", None),
        }

    mean_loss = total_nll / total_tokens
    return {
        "val_loss": mean_loss,
        "perplexity": compute_perplexity(mean_loss),
        "num_tokens": total_tokens,
        "num_batches": num_batches,
        "num_examples": num_examples,
        "batch_size": getattr(dataloader, "batch_size", None),
    }


def evaluate_sft_sources(
    model: torch.nn.Module,
    dataset: Any,
    batch_size: int,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute separate validation metrics per source and across Q&A-only rows."""
    sources: list[str] = getattr(dataset, "sources", [])
    if not sources or len(sources) != len(dataset):
        return {}

    results: dict[str, dict[str, Any]] = {}
    for src in sorted(set(sources)):
        idxs = [i for i, s in enumerate(sources) if s == src]
        if not idxs:
            continue
        loader = DataLoader(Subset(dataset, idxs), batch_size=batch_size, shuffle=False)
        results[src] = evaluate_model(model, loader, device=device, max_batches=max_batches)

    qa_idxs = [i for i, s in enumerate(sources) if s in {"smoltalk", "gsm8k", "math_drills"}]
    if qa_idxs and len(qa_idxs) != len(sources):
        loader = DataLoader(Subset(dataset, qa_idxs), batch_size=batch_size, shuffle=False)
        results["qa_only"] = evaluate_model(model, loader, device=device, max_batches=max_batches)
    return results


def extract_numeric_final_answer(text: str) -> str | None:
    """Extract normalized final numeric answer from model output or GSM8K solution."""
    import re

    m_final = re.findall(r"(?:Final Answer|####)\s*[:=]?\s*([-+]?\$?[\d,]+(?:\.\d+)?)", text, re.I)
    if m_final:
        return m_final[-1].replace("$", "").replace(",", "").strip()
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None
