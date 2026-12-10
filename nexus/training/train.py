"""Reproducible PyTorch training loop with gradient accumulation, eval, and resume."""

import json
import math
import random
import time
from collections import deque
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from nexus.config import TrainingConfig
from nexus.evaluation.evaluate import evaluate_model
from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer
from nexus.training.checkpoint import load_checkpoint, save_checkpoint
from nexus.training.metrics import MetricsLogger, peak_cuda_memory_mb
from nexus.training.optimizer import build_adamw
from nexus.training.scheduler import build_warmup_cosine_scheduler


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str) -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into an actual torch.device."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("TrainingConfig requested CUDA, but torch.cuda.is_available() is False")
    return torch.device(device_pref)


def resolve_amp_dtype(precision_pref: str, device: torch.device) -> torch.dtype | None:
    """Choose mixed-precision autocast dtype only when supported on CUDA."""
    if device.type != "cuda" or precision_pref == "fp32":
        return None
    if precision_pref == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if precision_pref == "fp16":
        return torch.float16
    if precision_pref == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"Unsupported precision setting: {precision_pref}")


def _infinite_batches(dataloader: DataLoader):
    while True:
        yield from dataloader


def train_model(
    model_config: ModelConfig,
    training_config: TrainingConfig,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    output_dir: str | Path,
    resume_from: str | Path | None = None,
    init_from: str | Path | None = None,
    tokenizer_sha256: str = "unrecorded",
    dataset_manifest_hash: str = "unrecorded",
    max_val_batches: int | None = None,
    git_commit: str = "unrecorded",
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Train NexusTransformer from random initialization or resume from checkpoint."""
    seed_everything(training_config.seed)
    device = resolve_device(training_config.device)
    amp_dtype = resolve_amp_dtype(training_config.precision, device)

    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    logger = MetricsLogger(out_dir / "metrics.jsonl")

    model = NexusTransformer(model_config).to(device)
    optimizer = build_adamw(
        model,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=training_config.warmup_steps,
        max_steps=training_config.max_steps,
        learning_rate=training_config.learning_rate,
        min_learning_rate=training_config.min_learning_rate,
    )
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    global_step = 0
    data_batch_offset = 0
    best_val_loss = float("inf")
    if resume_from is not None and Path(resume_from).is_file():
        ckpt = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_scaler else None,
            map_location=device,
            restore_rng=True,
        )
        global_step = int(ckpt["global_step"])
        data_batch_offset = int(ckpt.get("data_batch_offset", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    elif init_from is not None and Path(init_from).is_file():
        init_ckpt = load_checkpoint(init_from, model=model, map_location=device, restore_rng=False)
        init_tok = init_ckpt.get("tokenizer_sha256")
        if (
            tokenizer_sha256 != "unrecorded"
            and init_tok not in (None, "unrecorded")
            and init_tok != tokenizer_sha256
        ):
            raise ValueError(
                f"init_from tokenizer_sha256 ({init_tok}) does not match SFT tokenizer ({tokenizer_sha256})"
            )
        init_cfg = init_ckpt.get("model_config")
        if isinstance(init_cfg, dict):
            arch_keys = (
                "vocab_size",
                "context_length",
                "n_layers",
                "n_heads",
                "d_model",
                "d_ff",
                "weight_tying",
            )
            for key in arch_keys:
                if key in init_cfg and getattr(model_config, key) != init_cfg[key]:
                    raise ValueError(
                        f"init_from model_config mismatch on {key}: "
                        f"{init_cfg[key]} vs {getattr(model_config, key)}"
                    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_utc = datetime.now(UTC).isoformat()
    start_time = time.perf_counter()
    batch_iter = _infinite_batches(train_loader)
    if data_batch_offset > 0 and len(train_loader) > 0:
        # Advance dataloader to the saved micro-batch position within the epoch.
        for _ in range(data_batch_offset % len(train_loader)):
            next(batch_iter)
    grad_accum = training_config.gradient_accumulation_steps
    last_train_loss: float | None = None
    recent_losses: deque[float] = deque(maxlen=50)
    last_val_metrics: dict[str, Any] | None = None

    model.train()
    optimizer.zero_grad(set_to_none=True)
    target_step = training_config.max_steps
    if stop_after_steps is not None:
        target_step = min(target_step, global_step + stop_after_steps)

    try:
        while global_step < target_step:
            step_t0 = time.perf_counter()
            accum_loss = 0.0
            tokens_this_step = 0

            for _ in range(grad_accum):
                input_ids, targets = next(batch_iter)
                data_batch_offset += 1
                input_ids = input_ids.to(device)
                targets = targets.to(device)
                tokens_this_step += int(input_ids.numel())

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_dtype is not None,
                ):
                    _, loss = model(input_ids, targets=targets)
                    if loss is None:
                        raise RuntimeError("Model returned None loss during training")
                    scaled_loss = loss / grad_accum

                if not math.isfinite(float(loss.item())):
                    raise FloatingPointError(
                        f"Non-finite training loss ({loss.item()}) at step {global_step + 1}"
                    )

                accum_loss += float(loss.item()) / grad_accum
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if training_config.grad_clip > 0.0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.grad_clip)

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            last_train_loss = accum_loss
            recent_losses.append(accum_loss)
            ema50 = sum(recent_losses) / len(recent_losses)
            step_elapsed = max(1e-6, time.perf_counter() - step_t0)
            current_lr = float(optimizer.param_groups[0]["lr"])

            if (
                global_step % training_config.log_interval == 0
                or global_step == training_config.max_steps
            ):
                log_payload: dict[str, Any] = {
                    "type": "train",
                    "step": global_step,
                    "loss": round(accum_loss, 6),
                    "loss_ema50": round(ema50, 6),
                    "lr": current_lr,
                    "tokens_per_sec": round(tokens_this_step / step_elapsed, 2),
                    "elapsed_sec": round(time.perf_counter() - start_time, 3),
                    "peak_cuda_mb": peak_cuda_memory_mb(),
                }
                if use_scaler:
                    log_payload["grad_scale"] = float(scaler.get_scale())
                logger.log(log_payload)

            is_eval_step = val_loader is not None and (
                global_step % training_config.eval_interval == 0
                or global_step == training_config.max_steps
            )
            is_best = False
            if is_eval_step and val_loader is not None:
                last_val_metrics = evaluate_model(
                    model, val_loader, device=device, max_batches=max_val_batches
                )
                val_loss = float(last_val_metrics["val_loss"])
                if math.isfinite(val_loss) and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    is_best = True
                logger.log({"type": "val", "step": global_step, **last_val_metrics})

            is_ckpt_step = (
                global_step % training_config.checkpoint_interval == 0
                or global_step == training_config.max_steps
            )
            if is_ckpt_step or is_best:
                save_checkpoint(
                    checkpoint_dir=ckpt_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    model_config=model_config,
                    training_config=training_config,
                    tokenizer_sha256=tokenizer_sha256,
                    dataset_manifest_hash=dataset_manifest_hash,
                    data_batch_offset=data_batch_offset,
                    scaler_state_dict=scaler.state_dict() if use_scaler else None,
                    is_best=is_best,
                    save_periodic=is_ckpt_step,
                )
    except KeyboardInterrupt:
        save_checkpoint(
            checkpoint_dir=ckpt_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            best_val_loss=best_val_loss,
            model_config=model_config,
            training_config=training_config,
            tokenizer_sha256=tokenizer_sha256,
            dataset_manifest_hash=dataset_manifest_hash,
            data_batch_offset=data_batch_offset,
            scaler_state_dict=scaler.state_dict() if use_scaler else None,
            is_best=False,
            save_periodic=True,
        )
        raise

    summary = {
        "run_name": training_config.run_name,
        "git_commit": git_commit,
        "start_utc": start_utc,
        "end_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - start_time, 3),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "precision": str(amp_dtype or "fp32"),
        "parameter_count": model.count_parameters(),
        "global_step": global_step,
        "last_train_loss": last_train_loss,
        "last_train_loss_ema50": (
            round(sum(recent_losses) / len(recent_losses), 6) if recent_losses else None
        ),
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "last_val_metrics": last_val_metrics,
        "peak_cuda_mb": peak_cuda_memory_mb(),
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_manifest_hash": dataset_manifest_hash,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
