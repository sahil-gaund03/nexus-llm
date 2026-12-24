"""Isolated experimental KV-cache FP32 ONNX exporter and Python parity validator.

Does NOT modify `nexus/model/*`, `nexus/export/export_onnx.py`, or the validated stateless
`model_fp32.onnx` baseline. Uses the existing `Exp-1b` weights read-only to test unified
prefill/decode KV caching with explicit `position_ids` (learned absolute embeddings).
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from nexus.data.sft import format_sft_prompt
from nexus.evaluation.generate import generate_tokens
from nexus.model.config import ModelConfig
from nexus.model.transformer import NexusTransformer
from tokenizer.train_tokenizer import load_tokenizer

PROPOSED_MAX_ABS_DIFF_TARGET = 1e-4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _KVCacheNexusWrapper(nn.Module):
    """Read-only view of `NexusTransformer` exposing explicit past/present KV tensors."""

    def __init__(self, model: NexusTransformer) -> None:
        super().__init__()
        self.model = model
        self.n_layers = model.config.n_layers
        self.n_heads = model.config.n_heads
        self.d_model = model.config.d_model
        self.head_dim = model.config.head_dim
        self.scale = 1.0 / (self.head_dim**0.5)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *past_kv: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Compute logits `(B, T_new, V)` plus updated `(present_k_i, present_v_i)` tensors.

        Args:
            input_ids: int64 `(B, T_new)`
            position_ids: int64 `(B, T_new)` absolute indices in `[0, context_length - 1]`
            past_kv: `2 * n_layers` flat tensors `(past_k_0, past_v_0, ..., past_k_{L-1}, past_v_{L-1})`,
                each float32 `(B, n_heads, T_past, head_dim)` (`T_past = 0` for prefill).
        """
        bsz, t_new = input_ids.shape
        tok_emb = self.model.embeddings.token_embedding(input_ids)
        pos_emb = self.model.embeddings.position_embedding(position_ids)
        x = tok_emb + pos_emb  # dropout is no-op in eval()

        presents: list[torch.Tensor] = []
        # Compute causal mask once across layers: k_pos <= q_pos for every (q_pos, k_pos).
        past_len = past_kv[0].shape[2]
        total_len = past_len + t_new
        k_positions = torch.arange(total_len, device=input_ids.device, dtype=torch.long)
        # (B, 1, T_new, T_total) boolean: True = allowed, False = masked future key
        allow_mask = k_positions.view(1, 1, 1, total_len) <= position_ids.view(bsz, 1, t_new, 1)

        for idx, block in enumerate(self.model.blocks):
            past_k = past_kv[2 * idx]
            past_v = past_kv[2 * idx + 1]

            h = block.ln_1(x)
            qkv = block.attn.qkv_proj(h)
            q, k, v = qkv.split(self.d_model, dim=-1)
            q = q.view(bsz, t_new, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, t_new, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, t_new, self.n_heads, self.head_dim).transpose(1, 2)

            k_cat = torch.cat([past_k, k], dim=2)
            v_cat = torch.cat([past_v, v], dim=2)
            presents.append(k_cat)
            presents.append(v_cat)

            scores = torch.matmul(q, k_cat.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(~allow_mask, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            context = torch.matmul(attn_weights, v_cat)
            context = context.transpose(1, 2).contiguous().view(bsz, t_new, self.d_model)
            x = x + block.attn.out_proj(context)
            x = x + block.mlp(block.ln_2(x))

        x = self.model.ln_final(x)
        logits = self.model.lm_head(x)
        return (logits, *presents)


def _load_model(ckpt_path: Path, expected_sha: str | None = None) -> tuple[NexusTransformer, ModelConfig, dict[str, Any], str]:
    actual_sha = sha256_file(ckpt_path)
    if expected_sha and actual_sha != expected_sha.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    model = NexusTransformer(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, cfg, payload, actual_sha


def _apply_rep_penalty_np(logits: np.ndarray, seen_ids: list[int], penalty: float) -> np.ndarray:
    if penalty == 1.0 or not seen_ids:
        return logits
    out = logits.copy()
    uniq = np.unique(np.asarray(seen_ids, dtype=np.int64))
    vals = out[uniq]
    out[uniq] = np.where(vals > 0.0, vals / penalty, vals * penalty)
    return out


def export_and_validate_kv(
    checkpoint_path: Path,
    stateless_onnx_path: Path,
    tokenizer_path: Path,
    benchmark_path: Path,
    output_dir: Path,
    expected_ckpt_sha256: str | None = None,
    opset_version: int = 17,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model, cfg, payload, ckpt_sha = _load_model(checkpoint_path, expected_ckpt_sha256)
    tok = load_tokenizer(tokenizer_path)
    eos_id = tok.token_to_id("<|eos|>")

    wrapper = _KVCacheNexusWrapper(model).eval()
    n_layers = cfg.n_layers
    n_heads = cfg.n_heads
    head_dim = cfg.head_dim

    input_names = ["input_ids", "position_ids"]
    output_names = ["logits"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "position_ids": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size", 1: "seq_len"},
    }
    for i in range(n_layers):
        input_names.extend([f"past_key_{i}", f"past_value_{i}"])
        output_names.extend([f"present_key_{i}", f"present_value_{i}"])
        dynamic_axes[f"past_key_{i}"] = {0: "batch_size", 2: "past_len"}
        dynamic_axes[f"past_value_{i}"] = {0: "batch_size", 2: "past_len"}
        dynamic_axes[f"present_key_{i}"] = {0: "batch_size", 2: "total_len"}
        dynamic_axes[f"present_value_{i}"] = {0: "batch_size", 2: "total_len"}

    # Trace with non-empty past_len=3 and seq_len=4 so dynamic axes never collapse to 0 or 1.
    dummy_ids = torch.zeros((1, 4), dtype=torch.long)
    dummy_pos = torch.arange(3, 7, dtype=torch.long).unsqueeze(0)
    dummy_past = tuple(
        torch.zeros((1, n_heads, 3, head_dim), dtype=torch.float32)
        for _ in range(2 * n_layers)
    )

    kv_onnx_path = output_dir / "model_kv_fp32_exp.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_pos, *dummy_past),
            str(kv_onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )
    onnx.checker.check_model(str(kv_onnx_path), full_check=True)

    # Start ORT sessions (single thread CPU, matching baseline comparison).
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess_kv = ort.InferenceSession(str(kv_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_base = ort.InferenceSession(str(stateless_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def empty_past() -> dict[str, np.ndarray]:
        return {
            name: np.zeros((1, n_heads, 0, head_dim), dtype=np.float32)
            for i in range(n_layers)
            for name in (f"past_key_{i}", f"past_value_{i}")
        }

    def run_kv_step(
        ids_arr: np.ndarray, pos_arr: np.ndarray, past_feed: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        feed = {"input_ids": ids_arr, "position_ids": pos_arr, **past_feed}
        outs = sess_kv.run(output_names, feed)
        logits = outs[0]
        next_past: dict[str, np.ndarray] = {}
        for i in range(n_layers):
            next_past[f"past_key_{i}"] = outs[1 + 2 * i]
            next_past[f"past_value_{i}"] = outs[2 + 2 * i]
        return logits, next_past

    # 1. Numerical parity: prefill + token-by-token KV decode vs stateless ONNX & PyTorch.
    rng = np.random.default_rng(42)
    logit_parity: list[dict[str, Any]] = []
    for p_len, d_steps in ((1, 4), (16, 16), (64, 32), (128, 32), (320, 16)):
        full_ids = rng.integers(0, cfg.vocab_size, size=(1, p_len + d_steps), dtype=np.int64)
        with torch.no_grad():
            pt_all, _ = model(torch.from_numpy(full_ids))
            pt_np = pt_all.numpy()
        base_np = sess_base.run(["logits"], {"input_ids": full_ids})[0]

        # Prefill step (T_past = 0, T_new = p_len)
        pref_pos = np.arange(0, p_len, dtype=np.int64)[None, :]
        pref_logits, past = run_kv_step(full_ids[:, :p_len], pref_pos, empty_past())
        pref_diff_pt = np.abs(pref_logits - pt_np[:, :p_len, :])
        pref_diff_base = np.abs(pref_logits - base_np[:, :p_len, :])

        # Decode steps (T_new = 1 each)
        dec_chunks: list[np.ndarray] = []
        for s in range(d_steps):
            abs_pos = p_len + s
            step_logits, past = run_kv_step(
                full_ids[:, abs_pos : abs_pos + 1],
                np.asarray([[abs_pos]], dtype=np.int64),
                past,
            )
            dec_chunks.append(step_logits)
        dec_all = np.concatenate(dec_chunks, axis=1)
        dec_diff_pt = np.abs(dec_all - pt_np[:, p_len:, :])
        dec_diff_base = np.abs(dec_all - base_np[:, p_len:, :])

        full_kv = np.concatenate([pref_logits, dec_all], axis=1)
        top1_vs_pt = float(np.mean(np.argmax(full_kv, axis=-1) == np.argmax(pt_np, axis=-1)))
        top1_vs_base = float(np.mean(np.argmax(full_kv, axis=-1) == np.argmax(base_np, axis=-1)))

        logit_parity.append(
            {
                "prefill_len": p_len,
                "decode_steps": d_steps,
                "prefill_max_abs_diff_vs_pt": float(np.max(pref_diff_pt)),
                "decode_max_abs_diff_vs_pt": float(np.max(dec_diff_pt)),
                "decode_mean_abs_diff_vs_pt": float(np.mean(dec_diff_pt)),
                "prefill_max_abs_diff_vs_stateless_onnx": float(np.max(pref_diff_base)),
                "decode_max_abs_diff_vs_stateless_onnx": float(np.max(dec_diff_base)),
                "top1_match_vs_pt": top1_vs_pt,
                "top1_match_vs_stateless_onnx": top1_vs_base,
                "within_1e4_target": bool(
                    max(float(np.max(pref_diff_pt)), float(np.max(dec_diff_pt)))
                    <= PROPOSED_MAX_ABS_DIFF_TARGET
                ),
            }
        )

    # 2. Exact boundary test at max context_length (512).
    full_512 = rng.integers(0, cfg.vocab_size, size=(1, cfg.context_length), dtype=np.int64)
    with torch.no_grad():
        pt_512 = model(torch.from_numpy(full_512))[0].numpy()
    p511_logits, past511 = run_kv_step(
        full_512[:, :511], np.arange(0, 511, dtype=np.int64)[None, :], empty_past()
    )
    last512_logits, past512 = run_kv_step(
        full_512[:, 511:512], np.asarray([[511]], dtype=np.int64), past511
    )
    diff_512 = float(np.max(np.abs(last512_logits - pt_512[:, 511:512, :])))
    boundary_512 = {
        "total_seq_len": int(past512["past_key_0"].shape[2]),
        "last_token_max_abs_diff_vs_pt": diff_512,
        "last_token_top1_match": bool(
            int(np.argmax(last512_logits[0, 0])) == int(np.argmax(pt_512[0, 511]))
        ),
    }

    # 3. Greedy autoregressive sequence agreement on all 8 existing parity cases.
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in bench["qa_items"]}
    probe_ids = [pid for pid in ("math_01", "sci_05", "cs_04", "gk_05") if pid in by_id]
    greedy_checks: list[dict[str, Any]] = []
    for rep in (1.0, 1.12):
        for pid in probe_ids:
            prompt_text = format_sft_prompt(by_id[pid]["question"], context=None)
            p_ids = list(tok.encode(prompt_text).ids)
            pt_gen = generate_tokens(
                model=model,
                prompt_ids=p_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                repetition_penalty=rep,
                penalty_scope="generated",
                eos_token_id=eos_id,
                fallback_start_id=eos_id or 3,
                seed=42,
            )

            t0 = time.perf_counter()
            p_arr = np.asarray([p_ids], dtype=np.int64)
            pos_arr = np.arange(0, len(p_ids), dtype=np.int64)[None, :]
            logits, past = run_kv_step(p_arr, pos_arr, empty_past())
            last_logits = logits[0, -1, :]
            kv_gen: list[int] = []
            for step in range(max_new_tokens):
                pen = _apply_rep_penalty_np(last_logits, kv_gen, rep)
                tok_id = int(np.argmax(pen))
                kv_gen.append(tok_id)
                if eos_id is not None and tok_id == eos_id:
                    break
                if step + 1 < max_new_tokens:
                    abs_pos = len(p_ids) + step
                    logits, past = run_kv_step(
                        np.asarray([[tok_id]], dtype=np.int64),
                        np.asarray([[abs_pos]], dtype=np.int64),
                        past,
                    )
                    last_logits = logits[0, 0, :]
            kv_sec = time.perf_counter() - t0
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(pt_gen, kv_gen, strict=False)) if a != b),
                (min(len(pt_gen), len(kv_gen)) if len(pt_gen) != len(kv_gen) else None),
            )
            greedy_checks.append(
                {
                    "id": pid,
                    "repetition_penalty": rep,
                    "exact_token_match": pt_gen == kv_gen,
                    "pt_len": len(pt_gen),
                    "kv_len": len(kv_gen),
                    "first_divergence_step": first_diff,
                    "stopped_on_eos": bool(kv_gen and kv_gen[-1] == eos_id),
                    "cpu_ort_kv_elapsed_sec": round(kv_sec, 4),
                    "cpu_ort_kv_tok_per_sec": round(len(kv_gen) / kv_sec, 2) if kv_sec > 0 else None,
                }
            )

    manifest = {
        "schema_version": "gen0_kv_exp_v1",
        "exported_utc": datetime.now(UTC).isoformat(),
        "precision": "fp32",
        "kv_cache": True,
        "opset_version": opset_version,
        "source_checkpoint_sha256": ckpt_sha,
        "stateless_baseline_onnx_sha256": sha256_file(stateless_onnx_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "kv_onnx_file": kv_onnx_path.name,
        "kv_onnx_bytes": kv_onnx_path.stat().st_size,
        "kv_onnx_sha256": sha256_file(kv_onnx_path),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "model_config": asdict(cfg),
        "logit_parity": logit_parity,
        "boundary_512": boundary_512,
        "greedy_sequence_checks": greedy_checks,
        "greedy_exact_match_count": sum(1 for c in greedy_checks if c["exact_token_match"]),
        "greedy_total_count": len(greedy_checks),
        "export_versions": {"torch": torch.__version__, "onnx": onnx.__version__, "ort": ort.__version__},
    }
    (output_dir / "kv_parity_report.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated KV-cache FP32 ONNX spike.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stateless-onnx", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-ckpt-sha256", default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    res = export_and_validate_kv(
        checkpoint_path=Path(args.checkpoint),
        stateless_onnx_path=Path(args.stateless_onnx),
        tokenizer_path=Path(args.tokenizer),
        benchmark_path=Path(args.benchmark),
        output_dir=Path(args.output_dir),
        expected_ckpt_sha256=args.expected_ckpt_sha256,
        opset_version=args.opset,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
