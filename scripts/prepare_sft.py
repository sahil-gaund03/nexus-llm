"""CLI script to build the curated Stage-2 Educational Q&A SFT dataset."""

import argparse
import json
from pathlib import Path

from nexus.data.sft import build_sft_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage-2 Educational Q&A SFT dataset.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--tokenizer-config", required=True)
    parser.add_argument("--replay-jsonl", default=None)
    parser.add_argument("--smoltalk-target", type=int, default=12_000)
    parser.add_argument("--gsm8k-target", type=int, default=7_500)
    parser.add_argument("--replay-target", type=int, default=3_500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args()

    tok_meta = json.loads(Path(args.tokenizer_config).read_text(encoding="utf-8"))
    tok_sha = tok_meta.get("tokenizer_sha256", "unrecorded")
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
    )
    print(json.dumps(manifest["sft_files"], indent=2))


if __name__ == "__main__":
    main()
