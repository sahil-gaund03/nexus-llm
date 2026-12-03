"""Integration tests for checkpoint save, atomic resume, retention, and eval parity."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from nexus.config import TrainingConfig
from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer
from nexus.training.checkpoint import capture_rng_state, load_checkpoint, restore_rng_state
from nexus.training.train import train_model


def _tiny_setup():
    m_cfg = ModelConfig(
        name="ckpt-test",
        status="test",
        vocab_size=64,
        context_length=16,
        n_layers=2,
        n_heads=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
    )
    torch.manual_seed(123)
    toks = torch.randint(0, 64, (16, 17), dtype=torch.long)
    train_ds = TensorDataset(toks[:12, :-1], toks[:12, 1:])
    val_ds = TensorDataset(toks[12:, :-1], toks[12:, 1:])
    return m_cfg, train_ds, val_ds


def _train_cfg(max_steps: int, retention: int = 2) -> TrainingConfig:
    return TrainingConfig(
        run_name="ckpt-resume-test",
        status="test",
        seed=42,
        device="cpu",
        precision="fp32",
        batch_size=4,
        gradient_accumulation_steps=1,
        max_steps=max_steps,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        weight_decay=0.01,
        warmup_steps=1,
        grad_clip=1.0,
        log_interval=1,
        eval_interval=2,
        checkpoint_interval=1,
        checkpoint_retention=retention,
    )


def test_checkpoint_resume_and_retention(tmp_path: Path) -> None:
    m_cfg, train_ds, val_ds = _tiny_setup()

    # Continuous 4-step run
    cont_dir = tmp_path / "continuous"
    sum_cont = train_model(
        model_config=m_cfg,
        training_config=_train_cfg(max_steps=4, retention=2),
        train_loader=DataLoader(train_ds, batch_size=4, shuffle=False),
        val_loader=DataLoader(val_ds, batch_size=4, shuffle=False),
        output_dir=cont_dir,
    )

    # Split run: 2 steps of a 4-step schedule -> resume -> finish 4 steps
    res_dir = tmp_path / "resumed"
    sum_part1 = train_model(
        model_config=m_cfg,
        training_config=_train_cfg(max_steps=4, retention=2),
        train_loader=DataLoader(train_ds, batch_size=4, shuffle=False),
        val_loader=DataLoader(val_ds, batch_size=4, shuffle=False),
        output_dir=res_dir,
        stop_after_steps=2,
    )
    assert sum_part1["global_step"] == 2
    assert (res_dir / "checkpoints" / "latest.pt").is_file()
    assert (res_dir / "checkpoints" / "best_val.pt").is_file()

    sum_part2 = train_model(
        model_config=m_cfg,
        training_config=_train_cfg(max_steps=4, retention=2),
        train_loader=DataLoader(train_ds, batch_size=4, shuffle=False),
        val_loader=DataLoader(val_ds, batch_size=4, shuffle=False),
        output_dir=res_dir,
        resume_from=res_dir / "checkpoints" / "latest.pt",
    )
    assert sum_part2["global_step"] == 4
    assert len(list((res_dir / "checkpoints").glob("step_*.pt"))) <= 2

    # Reload both models and verify identical evaluation logits
    m_cont = NexusTransformer(m_cfg)
    m_res = NexusTransformer(m_cfg)
    load_checkpoint(cont_dir / "checkpoints" / "latest.pt", m_cont, restore_rng=False)
    load_checkpoint(res_dir / "checkpoints" / "latest.pt", m_res, restore_rng=False)
    m_cont.eval()
    m_res.eval()

    probe = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        logits_c, _ = m_cont(probe)
        logits_r, _ = m_res(probe)

    assert torch.allclose(logits_c, logits_r, atol=1e-5)
    assert abs(sum_cont["last_train_loss"] - sum_part2["last_train_loss"]) < 1e-5


def test_restore_rng_state_coerces_dtype_and_device() -> None:
    state = capture_rng_state()
    assert state["torch_cpu"].device.type == "cpu"
    # Simulate non-uint8 tensor coercion path without requiring local CUDA hardware.
    coerced_state = {**state, "torch_cpu": state["torch_cpu"].to(torch.int32)}
    restore_rng_state(coerced_state)
