"""Unit tests proving strict causal masking (zero future-token leakage)."""

import torch

from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer


def _causal_test_model() -> NexusTransformer:
    cfg = ModelConfig(
        name="causal-test",
        status="test",
        vocab_size=64,
        context_length=20,
        n_layers=2,
        n_heads=4,
        d_model=32,
        d_ff=128,
        dropout=0.0,
    )
    model = NexusTransformer(cfg)
    model.eval()
    return model


def test_future_tokens_do_not_affect_past_logits() -> None:
    torch.manual_seed(0)
    model = _causal_test_model()

    x1 = torch.randint(0, 64, (2, 12))
    x2 = x1.clone()
    # Mutate all tokens from index 5 onward
    x2[:, 5:] = (x2[:, 5:] + 7) % 64

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    assert torch.allclose(logits1[:, :5, :], logits2[:, :5, :], atol=1e-6)
    assert not torch.allclose(logits1[:, 5:, :], logits2[:, 5:, :], atol=1e-6)


def test_future_inputs_have_zero_gradient_on_past_logits() -> None:
    torch.manual_seed(1)
    model = _causal_test_model()
    x = torch.randint(0, 64, (1, 10))

    emb = model.embeddings(x).detach().requires_grad_(True)
    h = emb
    for block in model.blocks:
        h = block(h)
    logits = model.lm_head(model.ln_final(h))

    # Differentiate logits at position t=4 with respect to input embeddings
    target_pos = 4
    logits[:, target_pos, :].sum().backward()
    assert emb.grad is not None

    past_grad = emb.grad[:, : target_pos + 1, :].abs().max().item()
    future_grad = emb.grad[:, target_pos + 1 :, :].abs().max().item()
    assert past_grad > 0.0
    assert future_grad == 0.0
