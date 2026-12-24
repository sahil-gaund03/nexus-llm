"""Stateless FP32 ONNX exporter for NEXUS-LLM (`NexusTransformer`)."""

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnx
import torch
import torch.nn as nn

from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer


class _LogitsOnlyWrapper(nn.Module):
    """Strip the optional `(logits, loss)` tuple so ONNX emits a single logits tensor."""

    def __init__(self, model: NexusTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(input_ids)
        return logits


def sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint_model(
    checkpoint_path: Path,
    expected_ckpt_sha256: str | None = None,
    expected_tokenizer_sha256: str | None = None,
) -> tuple[NexusTransformer, ModelConfig, dict[str, Any], str]:
    """Load a PyTorch checkpoint read-only on CPU and verify integrity metadata."""
    ckpt_sha = sha256_file(checkpoint_path)
    if expected_ckpt_sha256 and ckpt_sha != expected_ckpt_sha256.lower():
        raise ValueError(
            f"Checkpoint SHA-256 mismatch: expected {expected_ckpt_sha256}, got {ckpt_sha}"
        )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tok_sha = str(payload.get("tokenizer_sha256", "unrecorded"))
    if expected_tokenizer_sha256 and tok_sha != expected_tokenizer_sha256.lower():
        raise ValueError(
            f"Tokenizer SHA-256 mismatch in checkpoint: expected {expected_tokenizer_sha256}, got {tok_sha}"
        )

    cfg = ModelConfig(**payload["model_config"])
    model = NexusTransformer(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, cfg, payload, ckpt_sha


def export_fp32_onnx(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    tokenizer_path: str | Path | None = None,
    expected_ckpt_sha256: str | None = None,
    opset_version: int = 17,
    filename: str = "model_fp32.onnx",
) -> dict[str, Any]:
    """Export a `NexusTransformer` checkpoint to stateless FP32 ONNX with metadata manifest."""
    ckpt_path = Path(checkpoint_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    disk_tok_sha = sha256_file(Path(tokenizer_path)) if tokenizer_path else None
    model, cfg, payload, ckpt_sha = load_checkpoint_model(
        ckpt_path,
        expected_ckpt_sha256=expected_ckpt_sha256,
        expected_tokenizer_sha256=disk_tok_sha,
    )

    # Guard against pre-existing sidecar files confusing the external-data inventory.
    before_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    onnx_path = out_dir / filename
    wrapper = _LogitsOnlyWrapper(model).eval()
    dummy_input = torch.zeros((1, min(8, cfg.context_length)), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_input,),
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size", 1: "seq_len"},
            },
        )

    onnx.checker.check_model(str(onnx_path), full_check=True)
    after_files = sorted(p for p in out_dir.iterdir() if p.is_file())
    external_files = [
        {
            "file": p.name,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in after_files
        if p.name != onnx_path.name
        and p.name not in before_files
        and p.name != "artifacts_manifest.json"
    ]

    manifest: dict[str, Any] = {
        "schema_version": "gen0_fp32_export_v1",
        "exported_utc": datetime.now(UTC).isoformat(),
        "precision": "fp32",
        "kv_cache": False,
        "opset_version": opset_version,
        "source_checkpoint_path": str(ckpt_path),
        "source_checkpoint_bytes": ckpt_path.stat().st_size,
        "source_checkpoint_sha256": ckpt_sha,
        "global_step": int(payload.get("global_step", -1)),
        "parameter_count": model.count_parameters(),
        "dataset_manifest_hash": str(payload.get("dataset_manifest_hash", "unrecorded")),
        "tokenizer_sha256": str(payload.get("tokenizer_sha256", "unrecorded")),
        "tokenizer_bytes": Path(tokenizer_path).stat().st_size if tokenizer_path else None,
        "onnx_file": onnx_path.name,
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": sha256_file(onnx_path),
        "external_data_files": external_files,
        "model_config": asdict(cfg),
        "export_versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
        },
        "note": "Informational export metadata only; expected SHA-256 digests must be pinned in trusted app release config.",
    }
    manifest_path = out_dir / "artifacts_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NEXUS PyTorch checkpoint to FP32 ONNX.")
    parser.add_argument("--checkpoint", required=True, help="Source .pt checkpoint (read-only).")
    parser.add_argument("--output-dir", required=True, help="Output directory for ONNX + manifest.")
    parser.add_argument("--tokenizer", default=None, help="tokenizer.json for SHA-256 check.")
    parser.add_argument("--expected-ckpt-sha256", default=None, help="Expected checkpoint SHA-256.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--filename", default="model_fp32.onnx", help="Output ONNX filename.")
    args = parser.parse_args()

    manifest = export_fp32_onnx(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        expected_ckpt_sha256=args.expected_ckpt_sha256,
        opset_version=args.opset,
        filename=args.filename,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
