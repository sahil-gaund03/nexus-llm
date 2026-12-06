"""Atomic checkpoint saving, loading, and retention management for NEXUS-LLM."""

import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import tokenizers
import torch

from nexus.config import TrainingConfig
from nexus.model.config import ModelConfig


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states on CPU for deterministic resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = [t.cpu() for t in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore saved RNG states (coercing tensors to CPU uint8 even if loaded on CUDA)."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].detach().cpu().to(torch.uint8))
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        cuda_states = [t.detach().cpu().to(torch.uint8) for t in state["torch_cuda_all"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _enforce_retention(checkpoint_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    periodic = sorted(checkpoint_dir.glob("step_*.pt"))
    for old_ckpt in periodic[:-keep_last]:
        old_ckpt.unlink(missing_ok=True)


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_step: int,
    best_val_loss: float,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    tokenizer_sha256: str = "unrecorded",
    dataset_manifest_hash: str = "unrecorded",
    data_batch_offset: int = 0,
    scaler_state_dict: dict[str, Any] | None = None,
    is_best: bool = False,
    save_periodic: bool = True,
) -> Path:
    """Atomically save resumable training state (`latest.pt`, optional `step_*.pt`, `best_val.pt`)."""
    ckpt_dir = Path(checkpoint_dir)
    payload: dict[str, Any] = {
        "global_step": global_step,
        "data_batch_offset": data_batch_offset,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler_state_dict,
        "rng_state": capture_rng_state(),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_manifest_hash": dataset_manifest_hash,
        "software_versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "tokenizers": tokenizers.__version__,
        },
    }

    latest_path = ckpt_dir / "latest.pt"
    _atomic_torch_save(payload, latest_path)

    if save_periodic:
        step_path = ckpt_dir / f"step_{global_step:07d}.pt"
        _atomic_torch_save(payload, step_path)
        _enforce_retention(ckpt_dir, training_config.checkpoint_retention)

    if is_best:
        best_path = ckpt_dir / "best_val.pt"
        _atomic_torch_save(payload, best_path)

    return latest_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load checkpoint into model (and optionally optimizer/scheduler/scaler/RNG)."""
    ckpt = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if restore_rng and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return ckpt
