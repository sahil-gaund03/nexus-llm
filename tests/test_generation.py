"""Unit tests for text generation controls, EOS stopping, and perplexity safety."""

import pytest
import torch

from nexus.evaluation.generate import generate_tokens
from nexus.evaluation.perplexity import compute_perplexity
from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer


def _gen_model(dropout: float = 0.2) -> NexusTransformer:
    cfg = ModelConfig(
        name="gen-test",
        status="test",
        vocab_size=32,
        context_length=16,
        n_layers=2,
        n_heads=2,
        d_model=16,
        d_ff=32,
        dropout=dropout,
        weight_tying=False,
    )
    return NexusTransformer(cfg)


def test_greedy_generation_deterministic_and_restores_mode() -> None:
    model = _gen_model(dropout=0.5)
    model.train()  # Confirm generate_tokens disables dropout during inference & restores mode
    out1 = generate_tokens(model, [1, 2, 3], max_new_tokens=6, temperature=0.0)
    out2 = generate_tokens(model, [1, 2, 3], max_new_tokens=6, temperature=0.0)
    assert model.training is True
    assert out1 == out2
    assert len(out1) == 6
    assert all(0 <= t < 32 for t in out1)


def test_eos_stopping_and_max_new_tokens() -> None:
    model = _gen_model(dropout=0.0)
    eos_id = 3
    # Bias lm_head weights strongly toward eos_id so greedy decoding hits EOS on step 1.
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[eos_id].fill_(10.0)
        model.ln_final.bias.fill_(1.0)  # Ensure non-zero input to lm_head

    out = generate_tokens(model, [5, 6], max_new_tokens=10, temperature=0.0, eos_token_id=eos_id)
    assert out == [eos_id]
    assert generate_tokens(model, [5, 6], max_new_tokens=0) == []


def test_empty_prompt_and_seeded_sampling() -> None:
    model = _gen_model(dropout=0.0)
    s1 = generate_tokens(model, [], max_new_tokens=5, temperature=0.9, top_k=8, top_p=0.9, seed=7)
    s2 = generate_tokens(model, [], max_new_tokens=5, temperature=0.9, top_k=8, top_p=0.9, seed=7)
    assert s1 == s2
    assert len(s1) == 5


def test_perplexity_guards() -> None:
    assert abs((compute_perplexity(0.0) or 0.0) - 1.0) < 1e-9
    assert compute_perplexity(-0.1) is None
    assert compute_perplexity(float("nan")) is None
    assert compute_perplexity(float("inf")) is None
    assert compute_perplexity(800.0) is None


def test_repetition_penalty_scopes_generated_vs_all() -> None:
    model = _gen_model(dropout=0.0)
    with torch.no_grad():
        # Set tied/untied output logits cleanly so token 5 is slightly higher than token 6.
        model.lm_head.weight.zero_()
        model.ln_final.bias.fill_(1.0)
        model.lm_head.weight[5].fill_(2.0)
        model.lm_head.weight[6].fill_(1.5)

    # Default penalty_scope="generated" does not penalize prompt token 5 on step 1,
    # then penalizes generated token 5 on step 2 -> [5, 6].
    gen_scope = generate_tokens(
        model, [5], max_new_tokens=2, temperature=0.0, repetition_penalty=2.0
    )
    assert gen_scope == [5, 6]

    # Legacy penalty_scope="all" penalizes prompt token 5 immediately on step 1 -> [6].
    all_scope = generate_tokens(
        model,
        [5],
        max_new_tokens=1,
        temperature=0.0,
        repetition_penalty=2.0,
        penalty_scope="all",
    )
    assert all_scope == [6]

    with pytest.raises(ValueError, match="repetition_penalty"):
        generate_tokens(model, [5], max_new_tokens=1, repetition_penalty=0.9)
    with pytest.raises(ValueError, match="penalty_scope"):
        generate_tokens(model, [5], max_new_tokens=1, penalty_scope="invalid")
