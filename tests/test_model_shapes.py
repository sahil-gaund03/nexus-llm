"""Unit tests for NexusTransformer tensor shapes, gradient flow, and parameter counting."""

import pytest
import torch

from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer


def _tiny_config(**overrides) -> ModelConfig:
    defaults = {
        "name": "tiny-test",
        "status": "test",
        "vocab_size": 128,
        "context_length": 32,
        "n_layers": 2,
        "n_heads": 4,
        "d_model": 64,
        "d_ff": 256,
        "dropout": 0.1,
        "weight_tying": True,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)


@pytest.mark.parametrize("batch_size,seq_len", [(1, 1), (1, 32), (3, 16)])
def test_forward_shapes_and_finite_loss(batch_size: int, seq_len: int) -> None:
    cfg = _tiny_config()
    model = NexusTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

    logits, loss = model(x, targets=y)
    assert logits.shape == (batch_size, seq_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)


def test_backward_gradient_flow() -> None:
    cfg = _tiny_config()
    model = NexusTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))

    _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_sequence_exceeding_context_raises() -> None:
    cfg = _tiny_config(context_length=16)
    model = NexusTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 17))
    with pytest.raises(ValueError, match="context_length"):
        model(x)


def test_weight_tying_reduces_unique_parameters() -> None:
    tied = NexusTransformer(_tiny_config(weight_tying=True))
    untied = NexusTransformer(_tiny_config(weight_tying=False))
    diff = untied.count_parameters() - tied.count_parameters()
    assert diff == 128 * 64
