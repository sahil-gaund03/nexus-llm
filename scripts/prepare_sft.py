"""CLI script to build the curated Stage-3 Educational Q&A SFT dataset."""

import argparse
import json
from pathlib import Path

from nexus.data.sft import build_sft_corpus, encode_with_tokenizer_json
from nexus.evaluation.evaluate import QUALITATIVE_PROMPTS, SFT_QA_PROMPTS


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for SFT corpus preparation."""
    parser = argparse.ArgumentParser(description="Prepare Educational Q&A SFT dataset.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--tokenizer-config", required=True)
    parser.add_argument("--tokenizer-json", default=None)
    parser.add_argument("--replay-jsonl", default=None)
    parser.add_argument("--smoltalk-target", type=int, default=12_000)
    parser.add_argument("--gsm8k-target", type=int, default=7_000)
    parser.add_argument("--replay-target", type=int, default=1_200)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--grounded-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--smoltalk-curate", action="store_true")
    parser.add_argument("--smoltalk-shuffle-buffer", type=int, default=500)
    parser.add_argument("--smoltalk-category-targets", default=None)
    parser.add_argument("--smoltalk-max-scan", type=int, default=None)
    parser.add_argument("--max-smoltalk-train-token-share", type=float, default=None)
    parser.add_argument("--canonical-dedup", action="store_true")
    parser.add_argument("--question-only-decontam", action="store_true")
    parser.add_argument(
        "--decontaminate-benchmark-json",
        nargs="?",
        const="STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json",
        default=None,
    )
    parser.add_argument("--decontaminate-gsm8k-test", action="store_true")
    parser.add_argument("--preserve-solitary-calc", action="store_true")
    parser.add_argument("--math-drills-target", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    tok_cfg_path = Path(args.tokenizer_config)
    tok_meta = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    tok_sha = tok_meta.get("tokenizer_sha256", "unrecorded")
    tok_json = (
        Path(args.tokenizer_json)
        if args.tokenizer_json
        else tok_cfg_path.with_name("tokenizer.json")
    )
    encode_fn = encode_with_tokenizer_json(tok_json) if tok_json.is_file() else None

    question_only_decontam = (
        args.question_only_decontam
        or args.decontaminate_benchmark_json is not None
        or args.decontaminate_gsm8k_test
    )
    decontam_prompts = SFT_QA_PROMPTS if question_only_decontam else QUALITATIVE_PROMPTS

    manifest = build_sft_corpus(
        output_dir=args.output_dir,
        manifest_path=args.manifest_path,
        tokenizer_sha256=tok_sha,
        replay_jsonl=args.replay_jsonl,
        smoltalk_target=args.smoltalk_target,
        gsm8k_target=args.gsm8k_target,
        replay_target=args.replay_target,
        seed=args.seed,
        val_fraction=args.val_fraction,
        context_length=args.context_length,
        encode_fn=encode_fn,
        decontaminate_prompts=decontam_prompts,
        grounded_fraction=args.grounded_fraction,
        curate_smoltalk=args.smoltalk_curate,
        smoltalk_shuffle_buffer=args.smoltalk_shuffle_buffer,
        smoltalk_category_targets=args.smoltalk_category_targets,
        smoltalk_max_scan=args.smoltalk_max_scan,
        max_smoltalk_train_token_share=args.max_smoltalk_train_token_share,
        canonical_dedup=args.canonical_dedup,
        question_only_decontam=question_only_decontam,
        decontaminate_benchmark_json=args.decontaminate_benchmark_json,
        decontaminate_gsm8k_test=args.decontaminate_gsm8k_test,
        preserve_solitary_calc=args.preserve_solitary_calc,
        math_drills_target=args.math_drills_target,
    )
    print(json.dumps(manifest["sft_files"], indent=2))


if __name__ == "__main__":
    main()
