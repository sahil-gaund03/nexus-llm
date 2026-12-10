"""CLI script to build the curated Stage-3 Educational Q&A SFT dataset."""

import argparse
import json
from pathlib import Path

from nexus.data.sft import build_sft_corpus, encode_with_tokenizer_json
from nexus.evaluation.evaluate import QUALITATIVE_PROMPTS


def main() -> None:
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
    args = parser.parse_args()

    tok_cfg_path = Path(args.tokenizer_config)
    tok_meta = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    tok_sha = tok_meta.get("tokenizer_sha256", "unrecorded")
    tok_json = (
        Path(args.tokenizer_json)
        if args.tokenizer_json
        else tok_cfg_path.with_name("tokenizer.json")
    )
    encode_fn = encode_with_tokenizer_json(tok_json) if tok_json.is_file() else None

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
        decontaminate_prompts=QUALITATIVE_PROMPTS,
        grounded_fraction=args.grounded_fraction,
    )
    print(json.dumps(manifest["sft_files"], indent=2))


if __name__ == "__main__":
    main()
