"""CLI runner for shard-backed / SFT training, checkpoint resume, evaluation, and sampling."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from nexus.config import load_model_config, load_training_config
from nexus.data.dataset import ShardedTokenDataset
from nexus.data.sft import SFTDataset, format_sft_prompt
from nexus.evaluation.evaluate import (
    QUALITATIVE_PROMPTS,
    SFT_QA_PROMPTS,
    STAGE1_CONTINUATION_PROMPTS,
    distinct_ngram_ratio,
    evaluate_model,
    evaluate_sft_sources,
    extract_numeric_final_answer,
    repeat_ngram_rate,
)
from nexus.evaluation.generate import generate_tokens
from nexus.model.transformer import NexusTransformer
from nexus.retrieval import BM25PassageRetriever
from nexus.training.checkpoint import load_checkpoint
from nexus.training.train import resolve_device, train_model
from tokenizer.train_tokenizer import load_tokenizer


def _git_short_hash(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "unrecorded"
    except Exception:
        return "unrecorded"


def _load_shard_datasets(
    manifest_path: str | Path,
    shards_dir: str | Path | None,
    context_length: int,
    tokenizer_json: str | Path | None = None,
    load_train: bool = True,
) -> tuple[dict, ShardedTokenDataset | SFTDataset | None, ShardedTokenDataset | SFTDataset | None]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if "sft_files" in manifest:
        if tokenizer_json is None:
            raise ValueError(
                "--tokenizer-json is required when training or evaluating on an SFT manifest"
            )
        tok = load_tokenizer(tokenizer_json)
        eos_id = tok.token_to_id("<|eos|>")
        pad_id = tok.token_to_id("<|pad|>") or 0
        if eos_id is None:
            raise ValueError("Tokenizer missing <|eos|> token")

        def _enc(text: str) -> list[int]:
            return tok.encode(text).ids

        sft_files = manifest["sft_files"]
        train_ds = (
            SFTDataset(
                sft_files["train_jsonl"],
                encode_fn=_enc,
                context_length=context_length,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            if load_train
            else None
        )
        val_path = sft_files.get("val_jsonl")
        val_ds = (
            SFTDataset(
                val_path,
                encode_fn=_enc,
                context_length=context_length,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
            if val_path and Path(val_path).is_file()
            else None
        )
        return manifest, train_ds, val_ds

    if shards_dir is None:
        raise ValueError("--shards-dir is required for pretraining shard manifests")
    sdir = Path(shards_dir)
    train_paths = [sdir / s["file"] for s in manifest["shards"]["train"]["shards"]]
    val_paths = [sdir / s["file"] for s in manifest["shards"]["val"]["shards"]]

    train_ds = (
        ShardedTokenDataset(train_paths, context_length=context_length) if load_train else None
    )
    val_ds = ShardedTokenDataset(val_paths, context_length=context_length) if val_paths else None
    return manifest, train_ds, val_ds


def _run_prompt_batch(
    model: NexusTransformer,
    tok: Any,
    prompts: list[tuple[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    repetition_penalty: float,
    penalty_scope: str,
    eos_id: int | None,
    fallback_id: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for idx, (label_prompt, encoded_prompt) in enumerate(prompts):
        gen_ids = generate_tokens(
            model,
            prompt_ids=tok.encode(encoded_prompt).ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if temperature > 0.0 else None,
            repetition_penalty=repetition_penalty,
            penalty_scope=penalty_scope,
            eos_token_id=eos_id,
            fallback_start_id=fallback_id,
            seed=base_seed + idx,
        )
        stopped_on_eos = bool(eos_id is not None and gen_ids and gen_ids[-1] == eos_id)
        samples.append(
            {
                "prompt": label_prompt,
                "formatted_prompt": encoded_prompt,
                "completion": tok.decode(gen_ids, skip_special_tokens=True),
                "generated_token_count": len(gen_ids),
                "stopped_on_eos": stopped_on_eos,
                "distinct_2": distinct_ngram_ratio(gen_ids, n=2),
                "distinct_3": distinct_ngram_ratio(gen_ids, n=3),
                "repeat_4gram": repeat_ngram_rate(gen_ids, n=4),
            }
        )
    return samples


def _evaluate_gsm8k_test(
    model: NexusTransformer,
    tok: Any,
    eos_id: int | None,
    fallback_id: int,
    max_samples: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test", streaming=True)
    correct = 0
    total = 0
    for row in ds:
        if total >= max_samples:
            break
        gold = extract_numeric_final_answer(row["answer"])
        if gold is None:
            continue
        prompt = format_sft_prompt(row["question"])
        gen_ids = generate_tokens(
            model,
            prompt_ids=tok.encode(prompt).ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=1.0,
            penalty_scope="generated",
            eos_token_id=eos_id,
            fallback_start_id=fallback_id,
            seed=42,
        )
        pred_text = tok.decode(gen_ids, skip_special_tokens=True)
        pred = extract_numeric_final_answer(pred_text)
        if pred == gold:
            correct += 1
        total += 1
    return {
        "split": "test",
        "evaluated": total,
        "exact_match_count": correct,
        "exact_match_accuracy": round(correct / max(1, total), 4),
    }


def cmd_train(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    model_cfg = load_model_config(args.model_config)
    train_cfg = load_training_config(args.train_config)
    if args.max_steps is not None:
        train_cfg = type(train_cfg)(**{**train_cfg.__dict__, "max_steps": args.max_steps})

    manifest, train_ds, val_ds = _load_shard_datasets(
        args.manifest,
        getattr(args, "shards_dir", None),
        model_cfg.context_length,
        tokenizer_json=getattr(args, "tokenizer_json", None),
        load_train=True,
    )
    if train_ds is None or len(train_ds) == 0:
        raise RuntimeError(
            f"Training dataset has 0 windows/examples for context_length={model_cfg.context_length}"
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= train_cfg.batch_size,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    tok_sha = manifest.get("tokenizer", {}).get("tokenizer_sha256", "unrecorded")
    ds_hash = manifest.get("tokenizer", {}).get("corpus_manifest_hash", "unrecorded")

    summary = train_model(
        model_config=model_cfg,
        training_config=train_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        init_from=getattr(args, "init_from", None),
        tokenizer_sha256=tok_sha,
        dataset_manifest_hash=ds_hash,
        max_val_batches=args.max_val_batches,
        git_commit=_git_short_hash(repo_root),
        stop_after_steps=args.stop_after_steps,
    )
    print(json.dumps(summary, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    model_cfg = load_model_config(args.model_config)
    device = resolve_device(args.device)
    manifest, _, val_ds = _load_shard_datasets(
        args.manifest,
        getattr(args, "shards_dir", None),
        model_cfg.context_length,
        tokenizer_json=getattr(args, "tokenizer_json", None),
        load_train=False,
    )
    if val_ds is None or len(val_ds) == 0:
        raise RuntimeError("Validation dataset has 0 windows for evaluation")

    model = NexusTransformer(model_cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, model=model, map_location=device, restore_rng=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    metrics = evaluate_model(model, val_loader, device=device, max_batches=args.max_val_batches)

    is_sft = "sft_files" in manifest
    per_source = (
        evaluate_sft_sources(
            model,
            val_ds,
            batch_size=args.batch_size,
            device=device,
            max_batches=args.max_val_batches,
        )
        if is_sft
        else {}
    )

    stage1_retention = None
    s1_manifest = getattr(args, "stage1_manifest", None)
    s1_shards = getattr(args, "stage1_shards_dir", None)
    if s1_manifest and s1_shards:
        _, _, s1_val_ds = _load_shard_datasets(
            s1_manifest, s1_shards, model_cfg.context_length, load_train=False
        )
        if s1_val_ds is not None and len(s1_val_ds) > 0:
            s1_loader = DataLoader(s1_val_ds, batch_size=args.batch_size, shuffle=False)
            stage1_retention = evaluate_model(
                model, s1_loader, device=device, max_batches=args.max_val_batches
            )

    tok = load_tokenizer(args.tokenizer_json)
    eos_id = tok.token_to_id("<|eos|>")
    fallback_id = eos_id if eos_id is not None else 3
    penalty_scope = getattr(args, "penalty_scope", "generated")

    if is_sft:
        cont_prompts = [(p, p) for p in STAGE1_CONTINUATION_PROMPTS]
        qa_prompts = [(p, format_sft_prompt(p)) for p in SFT_QA_PROMPTS]
        samples = _run_prompt_batch(
            model,
            tok,
            cont_prompts,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.repetition_penalty,
            penalty_scope,
            eos_id,
            fallback_id,
            args.seed,
        )
        qa_greedy = _run_prompt_batch(
            model,
            tok,
            qa_prompts,
            args.max_new_tokens,
            0.0,
            None,
            1.12,
            "generated",
            eos_id,
            fallback_id,
            args.seed,
        )
        samples.extend(qa_greedy)
        qa_sampled = _run_prompt_batch(
            model,
            tok,
            qa_prompts,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.repetition_penalty,
            penalty_scope,
            eos_id,
            fallback_id,
            args.seed + 100,
        )
    else:
        raw_prompts = [(p, p) for p in QUALITATIVE_PROMPTS]
        samples = _run_prompt_batch(
            model,
            tok,
            raw_prompts,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.repetition_penalty,
            penalty_scope,
            eos_id,
            fallback_id,
            args.seed,
        )
        qa_sampled = []

    grounded_samples: list[dict[str, Any]] = []
    retrieval_jsonl = getattr(args, "retrieval_jsonl", None)
    if is_sft and retrieval_jsonl and Path(retrieval_jsonl).is_file():
        retriever = BM25PassageRetriever.from_jsonl(retrieval_jsonl, max_docs=25_000)
        grounded_prompts = []
        for qp in SFT_QA_PROMPTS:
            hits = retriever.query(qp, top_k=1, min_matched_terms=2)
            ctx = hits[0].text if hits else None
            grounded_prompts.append((qp, format_sft_prompt(qp, context=ctx)))
        grounded_samples = _run_prompt_batch(
            model,
            tok,
            grounded_prompts,
            args.max_new_tokens,
            0.0,
            None,
            1.12,
            "generated",
            eos_id,
            fallback_id,
            args.seed,
        )

    gsm8k_eval = None
    gsm8k_samples = getattr(args, "gsm8k_max_samples", 0) or 0
    if is_sft and gsm8k_samples > 0:
        gsm8k_eval = _evaluate_gsm8k_test(
            model, tok, eos_id, fallback_id, gsm8k_samples, max(128, args.max_new_tokens)
        )

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "global_step": int(ckpt.get("global_step", -1)),
        "parameter_count": model.count_parameters(),
        "tokenizer_sha256": manifest.get("tokenizer", {}).get("tokenizer_sha256"),
        "eval_precision": "fp32",
        "decoding": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "penalty_scope": penalty_scope,
            "seed": args.seed,
        },
        "validation": metrics,
        "qualitative_samples": samples,
    }
    if per_source:
        report["per_source_validation"] = per_source
    if stage1_retention is not None:
        report["stage1_retention"] = stage1_retention
    if qa_sampled:
        report["qa_sampled_samples"] = qa_sampled
    if grounded_samples:
        report["grounded_qa_samples"] = grounded_samples
    if gsm8k_eval is not None:
        report["gsm8k_test"] = gsm8k_eval

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS-LLM shard-backed / SFT training & eval.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train or resume NEXUS-LLM on shards or SFT JSONL.")
    p_train.add_argument("--model-config", required=True)
    p_train.add_argument("--train-config", required=True)
    p_train.add_argument("--manifest", required=True)
    p_train.add_argument("--shards-dir", default=None)
    p_train.add_argument("--tokenizer-json", default=None)
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--resume-from", default=None)
    p_train.add_argument("--init-from", default=None)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--stop-after-steps", type=int, default=None)
    p_train.add_argument("--max-val-batches", type=int, default=None)

    p_eval = sub.add_parser("evaluate", help="Evaluate checkpoint and generate fixed prompts.")
    p_eval.add_argument("--model-config", required=True)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--shards-dir", default=None)
    p_eval.add_argument("--tokenizer-json", required=True)
    p_eval.add_argument("--stage1-manifest", default=None)
    p_eval.add_argument("--stage1-shards-dir", default=None)
    p_eval.add_argument("--retrieval-jsonl", default=None)
    p_eval.add_argument("--gsm8k-max-samples", type=int, default=0)
    p_eval.add_argument("--report-out", default=None)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--batch-size", type=int, default=32)
    p_eval.add_argument("--max-val-batches", type=int, default=None)
    p_eval.add_argument("--max-new-tokens", type=int, default=48)
    p_eval.add_argument("--temperature", type=float, default=0.8)
    p_eval.add_argument("--top-k", type=int, default=40)
    p_eval.add_argument("--repetition-penalty", type=float, default=1.15)
    p_eval.add_argument("--penalty-scope", choices=["generated", "all"], default="generated")
    p_eval.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "train":
        cmd_train(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
