"""ONNX numerical parity, greedy sequence parity, golden tokenizer vectors, and sampling eval."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from nexus.data.sft import format_sft_prompt
from nexus.evaluation.generate import generate_tokens
from nexus.export.export_onnx import load_checkpoint_model, sha256_file
from tokenizer.train_tokenizer import load_tokenizer

PROPOSED_MAX_ABS_DIFF_TARGET = 1e-4

_GOLDEN_TEXTS: list[str] = [
    "",
    " ",
    "   ",
    "\t\n\r\n",
    "\n\n",
    "Hello, world!",
    "Photosynthesis is the process by which plants convert light energy into chemical energy.",
    "Question: What is photosynthesis?\nAnswer:",
    "Question: What is photosynthesis?\nAnswer: Photosynthesis uses sunlight.",
    "Question: Explain the difference between RAM and storage.\nAnswer:",
    "Question: Solve for x: 2x + 5 = 15.\nAnswer:",
    "Question: What is the water cycle?\nAnswer:",
    " In mathematics, a prime number is an integer greater than 1.",
    " 12 18 60 2.5 150 12345 67890 0.001 -42 +7 $15.99 €20 £5.50",
    "12/60 = $0.2\n100 - 50 - 30 - 15 = $5\n\nFinal Answer: 5",
    "don't can't won't it's we're they've I'll I'd he's she's let's",
    "O'Brien's \"quoted\" text — em-dash, en-dash–test, ellipsis…",
    "a² + b² = c²; π ≈ 3.14159; x → ∞; ∑_{i=1}^n i = n(n+1)/2",
    "Temperature: 25°C, angle: 90°, μ = 0.5, σ² = 1.25, ≠ ≤ ≥",
    "Unicode samples: café résumé naïve über Straße Αθήνα Москва العربية 日本語 한국어",
    "Emoji samples: 🚀🧪🔬💡✅❌",
    "Specials: <|pad|><|unk|><|bos|><|eos|>",
    "<|bos|>Question: Hi\nAnswer: Hello!<|eos|>",
    "Leading space and trailing space   ",
    "Line1\nLine2\n\nLine3\n\n\nLine4",
    "code_like_ident foo_bar_baz x123 a+b*c/d (x+1)*(x-1) [1, 2, 3] {a: b}",
    "A" * 120,
    "0123456789" * 8,
    "Wait—what? Yes! No... Maybe? (Really.) [Note #1]",
    "https://example.com/path?a=1&b=2#frag",
    "1,000,000.00 / 2,500 = 400",
    "50% of 80 is 40; 25% of 80 is 20.",
    "  double  internal   spaces  here.",
    "single\ttab\tseparated\tvalues",
    "mixed123ABCdef!@#%^&*()_+-=[]{}|;:',.<>?/",
]


def build_tokenizer_golden_vectors(tokenizer_path: Path, extra_prompts: list[str] | None = None) -> dict[str, Any]:
    """Generate deterministic encode/decode golden vectors from `tokenizers==0.22.2`."""
    tok = load_tokenizer(tokenizer_path)
    texts = list(_GOLDEN_TEXTS)
    if extra_prompts:
        texts.extend(extra_prompts)

    # Also include seam-pair tests matching SFTDataset (`prompt` + leading-space `response`).
    seam_pairs = [
        ("Question: What is DNA?\nAnswer:", " DNA carries genetic instructions."),
        ("Question: Solve 2x+5=15.\nAnswer:", " Subtract 5 from both sides."),
        ("Context: Water freezes at 0 C.\nQuestion: At what temperature?\nAnswer:", " 0 C."),
    ]
    cases: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        ids = list(tok.encode(text).ids)
        cases.append(
            {
                "id": f"vec_{idx:03d}",
                "text": text,
                "ids": ids,
                "decoded_keep_special": tok.decode(ids, skip_special_tokens=False),
                "decoded_skip_special": tok.decode(ids, skip_special_tokens=True),
            }
        )

    seam_cases = []
    for idx, (prompt, resp) in enumerate(seam_pairs):
        p_ids = list(tok.encode(prompt).ids)
        r_ids = list(tok.encode(resp).ids)
        full_ids = list(tok.encode(prompt + resp).ids)
        seam_cases.append(
            {
                "id": f"seam_{idx:02d}",
                "prompt": prompt,
                "response": resp,
                "prompt_ids": p_ids,
                "response_ids": r_ids,
                "concat_matches_full": (p_ids + r_ids) == full_ids,
            }
        )

    # Incremental streaming decode across multi-byte UTF-8 tokens.
    stream_sample = "Area = πr² → 3.14 × 4 ≈ 12.56 €10 🚀"
    stream_ids = list(tok.encode(stream_sample).ids)
    stream_prefixes = [
        {"prefix_len": k, "ids": stream_ids[:k], "decoded": tok.decode(stream_ids[:k], skip_special_tokens=True)}
        for k in range(1, len(stream_ids) + 1)
    ]

    return {
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "vocab_size": tok.get_vocab_size(),
        "special_token_ids": {
            t: tok.token_to_id(t) for t in ("<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>")
        },
        "case_count": len(cases),
        "cases": cases,
        "seam_cases": seam_cases,
        "streaming_utf8_check": {
            "text": stream_sample,
            "ids": stream_ids,
            "prefixes": stream_prefixes,
        },
    }


def _apply_rep_penalty_np(logits: np.ndarray, seen_ids: list[int], penalty: float) -> np.ndarray:
    if penalty == 1.0 or not seen_ids:
        return logits
    out = logits.copy()
    uniq = np.unique(np.asarray(seen_ids, dtype=np.int64))
    vals = out[uniq]
    out[uniq] = np.where(vals > 0.0, vals / penalty, vals * penalty)
    return out


def _onnx_generate_greedy(
    session: ort.InferenceSession,
    prompt_ids: list[int],
    context_length: int,
    max_new_tokens: int,
    repetition_penalty: float,
    eos_token_id: int | None,
    penalty_scope: str = "generated",
) -> tuple[list[int], float]:
    ids = list(prompt_ids) if prompt_ids else [eos_token_id or 3]
    generated: list[int] = []
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        window = np.asarray([ids[-context_length:]], dtype=np.int64)
        logits = session.run(["logits"], {"input_ids": window})[0][0, -1, :]
        seen = generated[-context_length:] if penalty_scope == "generated" else ids[-context_length:]
        penalized = _apply_rep_penalty_np(logits, seen, repetition_penalty)
        tok_id = int(np.argmax(penalized))
        generated.append(tok_id)
        ids.append(tok_id)
        if eos_token_id is not None and tok_id == eos_token_id:
            break
    elapsed = time.perf_counter() - t0
    return generated, elapsed


def validate_onnx_parity(
    checkpoint_path: Path,
    onnx_path: Path,
    tokenizer_path: Path,
    benchmark_path: Path | None = None,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime FP32 logits and greedy sequences."""
    model, cfg, _, ckpt_sha = load_checkpoint_model(checkpoint_path)
    tok = load_tokenizer(tokenizer_path)
    eos_id = tok.token_to_id("<|eos|>")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # 1. Dynamic shape logit parity at T = 1, 16, 128, context_length.
    rng = np.random.default_rng(42)
    shape_checks: list[dict[str, Any]] = []
    seq_lengths = sorted({1, min(16, cfg.context_length), min(128, cfg.context_length), cfg.context_length})
    for t_len in seq_lengths:
        inp_np = rng.integers(0, cfg.vocab_size, size=(1, t_len), dtype=np.int64)
        inp_pt = torch.from_numpy(inp_np)
        with torch.no_grad():
            pt_logits, _ = model(inp_pt)
            pt_np = pt_logits.numpy()
        onnx_np = session.run(["logits"], {"input_ids": inp_np})[0]
        diff = np.abs(pt_np - onnx_np)
        top1_match = float(np.mean(np.argmax(pt_np, axis=-1) == np.argmax(onnx_np, axis=-1)))
        shape_checks.append(
            {
                "seq_len": t_len,
                "max_abs_diff": float(np.max(diff)),
                "mean_abs_diff": float(np.mean(diff)),
                "p99_abs_diff": float(np.percentile(diff, 99)),
                "top1_argmax_match_rate": top1_match,
                "within_proposed_1e4_target": bool(float(np.max(diff)) <= PROPOSED_MAX_ABS_DIFF_TARGET),
            }
        )

    # 2. Greedy autoregressive sequence parity on real benchmark prompts (if supplied).
    seq_checks: list[dict[str, Any]] = []
    if benchmark_path and benchmark_path.exists():
        bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
        by_id = {item["id"]: item for item in bench["qa_items"]}
        probe_ids = [pid for pid in ("math_01", "sci_05", "cs_04", "gk_05") if pid in by_id]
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
                ox_gen, ox_sec = _onnx_generate_greedy(
                    session=session,
                    prompt_ids=p_ids,
                    context_length=cfg.context_length,
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=rep,
                    eos_token_id=eos_id,
                )
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(pt_gen, ox_gen, strict=False)) if a != b),
                    (min(len(pt_gen), len(ox_gen)) if len(pt_gen) != len(ox_gen) else None),
                )
                seq_checks.append(
                    {
                        "id": pid,
                        "repetition_penalty": rep,
                        "exact_token_match": pt_gen == ox_gen,
                        "pt_len": len(pt_gen),
                        "onnx_len": len(ox_gen),
                        "first_divergence_step": first_diff,
                        "onnx_stopped_on_eos": bool(ox_gen and ox_gen[-1] == eos_id),
                        "onnx_elapsed_sec": round(ox_sec, 4),
                        "onnx_tok_per_sec": round(len(ox_gen) / ox_sec, 2) if ox_sec > 0 else None,
                    }
                )

    max_diff_overall = max(c["max_abs_diff"] for c in shape_checks)
    return {
        "source_checkpoint_sha256": ckpt_sha,
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "onnxruntime_version": ort.__version__,
        "proposed_max_abs_diff_target": PROPOSED_MAX_ABS_DIFF_TARGET,
        "proposed_target_met": bool(max_diff_overall <= PROPOSED_MAX_ABS_DIFF_TARGET),
        "max_abs_diff_overall": max_diff_overall,
        "dynamic_shape_logit_checks": shape_checks,
        "greedy_sequence_checks": seq_checks,
        "greedy_exact_match_count": sum(1 for c in seq_checks if c["exact_token_match"]),
        "greedy_total_count": len(seq_checks),
    }


def compare_candidate_sampling(
    checkpoint_path: Path,
    tokenizer_path: Path,
    benchmark_path: Path,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Compare benchmarked `(T=0.0, rep=1.12)` vs candidate `(T=0.6, top_k=25, rep=1.12)` in Python."""
    bench_dir = str(benchmark_path.parent)
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import run_diagnostic_benchmark as rdb  # type: ignore[import-not-found]

    model, _, _, ckpt_sha = load_checkpoint_model(checkpoint_path)
    tok = load_tokenizer(tokenizer_path)
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))

    greedy = rdb.run_benchmark_on_model(
        model=model,
        tok=tok,
        benchmark=bench,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=None,
        repetition_penalty=1.12,
        penalty_scope="generated",
        seed=42,
        modes=("mode_a",),
    )
    sampled = rdb.run_benchmark_on_model(
        model=model,
        tok=tok,
        benchmark=bench,
        max_new_tokens=max_new_tokens,
        temperature=0.6,
        top_k=25,
        repetition_penalty=1.12,
        penalty_scope="generated",
        seed=42,
        modes=("mode_a",),
    )
    return {
        "source_checkpoint_sha256": ckpt_sha,
        "benchmark_suite": bench.get("version", "stage6a_v2"),
        "max_new_tokens": max_new_tokens,
        "greedy_T0_0_rep1_12": {
            "summary": greedy["mode_a"]["summary"],
            "sample_previews": [
                {"id": it["id"], "eos": it["stopped_on_eos"], "rep4": it["repeat_4gram"], "preview": it["completion_preview"]}
                for it in greedy["mode_a"]["items"]
                if it["id"] in {"sci_05", "sci_01", "cs_03", "math_01"}
            ],
        },
        "candidate_T0_6_k25_rep1_12": {
            "summary": sampled["mode_a"]["summary"],
            "sample_previews": [
                {"id": it["id"], "eos": it["stopped_on_eos"], "rep4": it["repeat_4gram"], "preview": it["completion_preview"]}
                for it in sampled["mode_a"]["items"]
                if it["id"] in {"sci_05", "sci_01", "cs_03", "math_01"}
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ONNX parity and emit golden vectors.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--compare-sampling", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = Path(args.benchmark) if args.benchmark else None

    extra_prompts = []
    if bench_path and bench_path.exists():
        b = json.loads(bench_path.read_text(encoding="utf-8"))
        extra_prompts = [format_sft_prompt(it["question"]) for it in b["qa_items"][:10]]

    golden = build_tokenizer_golden_vectors(Path(args.tokenizer), extra_prompts=extra_prompts)
    (out_dir / "tokenizer_golden_vectors.json").write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")

    parity = validate_onnx_parity(
        checkpoint_path=Path(args.checkpoint),
        onnx_path=Path(args.onnx),
        tokenizer_path=Path(args.tokenizer),
        benchmark_path=bench_path,
        max_new_tokens=args.max_new_tokens,
    )
    (out_dir / "onnx_parity_report.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    result: dict[str, Any] = {"parity": parity, "golden_case_count": golden["case_count"]}
    if args.compare_sampling and bench_path is not None:
        sampling = compare_candidate_sampling(
            checkpoint_path=Path(args.checkpoint),
            tokenizer_path=Path(args.tokenizer),
            benchmark_path=bench_path,
            max_new_tokens=args.max_new_tokens,
        )
        (out_dir / "sampling_comparison_mode_a.json").write_text(json.dumps(sampling, indent=2), encoding="utf-8")
        result["sampling"] = sampling

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
