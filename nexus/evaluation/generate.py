"""Autoregressive next-token text generation for NEXUS-LLM."""

import torch
import torch.nn.functional as F

from nexus.model.transformer import NexusTransformer


def _filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.size(-1):
        return logits
    top_vals, _ = torch.topk(logits, top_k, dim=-1)
    cutoff = top_vals[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < cutoff, float("-inf"))


def _filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if not 0.0 < top_p < 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Remove tokens once cumulative probability exceeds top_p, always keeping top-1.
    sorted_remove = cumulative_probs > top_p
    sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
    sorted_remove[:, 0] = False

    remove_mask = torch.zeros_like(logits, dtype=torch.bool)
    remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
    return logits.masked_fill(remove_mask, float("-inf"))


def _apply_repetition_penalty(
    logits: torch.Tensor, seen_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    if penalty == 1.0 or seen_ids.numel() == 0:
        return logits
    penalized = logits.clone()
    unique_ids = torch.unique(seen_ids)
    vals = penalized[:, unique_ids]
    penalized[:, unique_ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return penalized


@torch.no_grad()
def generate_tokens(
    model: NexusTransformer,
    prompt_ids: list[int],
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    penalty_scope: str = "generated",
    eos_token_id: int | None = None,
    fallback_start_id: int = 3,
    seed: int | None = None,
) -> list[int]:
    """Generate continuation token IDs autoregressively from `prompt_ids`.

    Uses greedy decoding when `temperature <= 0.0`, otherwise applies temperature scaling,
    optional `top_k`, optional `top_p` nucleus filtering, and optional `repetition_penalty`.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0, got {repetition_penalty}")
    if penalty_scope not in {"generated", "all"}:
        raise ValueError(f"penalty_scope must be 'generated' or 'all', got {penalty_scope!r}")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    context_length = model.config.context_length

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    # Guard against empty prompt by seeding with a valid start/BOS token.
    seed_ids = list(prompt_ids) if prompt_ids else [fallback_start_id]
    idx = torch.tensor([seed_ids[-context_length:]], dtype=torch.long, device=device)

    generated: list[int] = []
    try:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_length:]
            logits, _ = model(idx_cond)
            if penalty_scope == "generated":
                gen_span = min(len(generated), context_length)
                seen_ids = idx[:, -gen_span:] if gen_span > 0 else idx[:, :0]
            else:
                seen_ids = idx_cond
            next_logits = _apply_repetition_penalty(
                logits[:, -1, :], seen_ids, repetition_penalty
            )  # (1, vocab_size)

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k is not None:
                    scaled = _filter_top_k(scaled, top_k)
                if top_p is not None:
                    scaled = _filter_top_p(scaled, top_p)
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1, generator=generator)

            token_id = int(next_token.item())
            generated.append(token_id)
            idx = torch.cat([idx, next_token], dim=1)

            if eos_token_id is not None and token_id == eos_token_id:
                break
    finally:
        if was_training:
            model.train()

    return generated
