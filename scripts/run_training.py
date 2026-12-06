"""CLI runner for shard-backed training, checkpoint resume, evaluation, and sampling."""

import argparse
import json
import subprocess
from pathlib import Path

from torch.utils.data import DataLoader

from nexus.config import load_model_config, load_training_config
from nexus.data.dataset import ShardedTokenDataset
from nexus.data.sft import SFTDataset
from nexus.evaluation.evaluate import evaluate_model
from nexus.evaluation.generate import generate_tokens
from nexus.model.transformer import NexusTransformer
from nexus.training.checkpoint import load_checkpoint
from nexus.training.train import resolve_device, train_model
from tokenizer.train_tokenizer import load_tokenizer

QUALITATIVE_PROMPTS: list[str] = [
    # Original 6 baseline prompts (for direct comparison across pilot, v1, v2, stem-v3)
    "Photosynthesis is",
    "A computer network is",
    "The water cycle",
    "In mathematics, a prime number",
    "A simple explanation of gravity:",
    "An algorithm is",
    # Expanded STEM & short-reasoning benchmark (Phase 3 audit suite)
    "Explain the water cycle.",
    "Why does ice float on liquid water?",
    "What is the role of DNA in cells?",
    "What is the Pythagorean theorem?",
    "Explain how to find the greatest common divisor of 12 and 18.",
    "Solve for x: 2x + 5 = 15.",
    "Explain the difference between RAM and storage.",
    "How does binary search work?",
    "If a car travels 60 km per hour for 2.5 hours, how far does it go?",
    "Why does a plant die if placed in a dark closet for weeks?",
]


def _distinct_bigram_ratio(token_ids: list[int]) -> float:
    if len(token_ids) < 2:
        return 1.0
    bigrams = list(zip(token_ids[:-1], token_ids[1:], strict=False))
    return round(len(set(bigrams)) / len(bigrams), 4)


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

    tok = load_tokenizer(args.tokenizer_json)
    eos_id = tok.token_to_id("<|eos|>")
    fallback_id = eos_id if eos_id is not None else 3
    samples = []
    for prompt in QUALITATIVE_PROMPTS:
        prompt_ids = tok.encode(prompt).ids
        gen_ids = generate_tokens(
            model,
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=eos_id,
            fallback_start_id=fallback_id,
            seed=args.seed,
        )
        samples.append(
            {
                "prompt": prompt,
                "completion": tok.decode(gen_ids, skip_special_tokens=True),
                "generated_token_count": len(gen_ids),
                "distinct_2": _distinct_bigram_ratio(gen_ids),
            }
        )

    report = {
        "checkpoint": str(args.checkpoint),
        "global_step": int(ckpt.get("global_step", -1)),
        "parameter_count": model.count_parameters(),
        "tokenizer_sha256": manifest.get("tokenizer", {}).get("tokenizer_sha256"),
        "decoding": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
        },
        "validation": metrics,
        "qualitative_samples": samples,
    }
    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS-LLM shard-backed training & evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train or resume NEXUS-LLM on binary shards.")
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
    p_eval.add_argument("--report-out", default=None)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--batch-size", type=int, default=16)
    p_eval.add_argument("--max-val-batches", type=int, default=None)
    p_eval.add_argument("--max-new-tokens", type=int, default=48)
    p_eval.add_argument("--temperature", type=float, default=0.8)
    p_eval.add_argument("--top-k", type=int, default=40)
    p_eval.add_argument("--repetition-penalty", type=float, default=1.15)
    p_eval.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "train":
        cmd_train(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
