"""Unit tests for FP32 ONNX export, parity validation, and golden tokenizer vectors."""

from pathlib import Path

import pytest
import torch

from nexus.config import TrainingConfig
from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer
from nexus.training.checkpoint import save_checkpoint
from tokenizer.train_tokenizer import train_bpe_tokenizer

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from nexus.export.export_onnx import export_fp32_onnx  # noqa: E402
from nexus.export.validate_export import (  # noqa: E402
    build_tokenizer_golden_vectors,
    validate_onnx_parity,
)


def test_fp32_onnx_export_and_parity_tiny(tmp_path: Path) -> None:
    """Tiny random model exports cleanly to FP32 ONNX with verified numerical parity."""
    corpus = [
        "Question: What is photosynthesis?\nAnswer: Plants use light energy.",
        "Question: Define a prime number.\nAnswer: An integer greater than 1.",
        "12 + 18 = 30; π ≈ 3.14; don't stop.",
    ]
    tok_meta = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=300, min_frequency=1)
    tok_path = tmp_path / "tok" / "tokenizer.json"

    mcfg = ModelConfig(
        name="tiny-export-test",
        status="test",
        vocab_size=300,
        context_length=32,
        n_layers=2,
        n_heads=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
    )
    tcfg = TrainingConfig(
        run_name="tiny-test",
        status="test",
        seed=42,
        device="cpu",
        precision="fp32",
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=1,
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        weight_decay=0.0,
        warmup_steps=0,
        grad_clip=1.0,
        log_interval=1,
        eval_interval=1,
        checkpoint_interval=1,
        checkpoint_retention=1,
    )
    model = NexusTransformer(mcfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    save_checkpoint(
        checkpoint_dir=tmp_path / "ckpt",
        model=model,
        optimizer=opt,
        scheduler=sched,
        global_step=1,
        best_val_loss=1.0,
        model_config=mcfg,
        training_config=tcfg,
        tokenizer_sha256=tok_meta["tokenizer_sha256"],
        is_best=True,
        save_periodic=False,
    )

    out_dir = tmp_path / "onnx"
    manifest = export_fp32_onnx(
        checkpoint_path=tmp_path / "ckpt" / "best_val.pt",
        output_dir=out_dir,
        tokenizer_path=tok_path,
    )
    assert manifest["precision"] == "fp32"
    assert manifest["kv_cache"] is False
    assert manifest["onnx_bytes"] > 0

    golden = build_tokenizer_golden_vectors(tok_path)
    assert golden["case_count"] >= 30
    assert all(c["concat_matches_full"] for c in golden["seam_cases"])

    parity = validate_onnx_parity(
        checkpoint_path=tmp_path / "ckpt" / "best_val.pt",
        onnx_path=out_dir / manifest["onnx_file"],
        tokenizer_path=tok_path,
        max_new_tokens=8,
    )
    assert parity["max_abs_diff_overall"] < 1e-4
    assert all(c["top1_argmax_match_rate"] == 1.0 for c in parity["dynamic_shape_logit_checks"])
