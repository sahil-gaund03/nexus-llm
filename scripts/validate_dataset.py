"""End-to-end dataset ingestion, cleaning, tokenizer training, sharding, and data-card generation."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nexus.data.clean import CleanConfig
from nexus.data.deduplicate import find_leakage
from nexus.data.shard import (
    iter_jsonl_texts,
    prepare_cleaned_splits,
    save_shard_manifest,
    split_result_to_dict,
    write_binary_shards,
)
from nexus.data.source import SourceSpec, stream_huggingface_dataset, stream_jsonl
from tokenizer.train_tokenizer import load_tokenizer, train_bpe_tokenizer


def render_data_card(manifest: dict[str, Any]) -> str:
    """Render docs/DATA_CARD.md strictly from actual run manifest statistics."""
    src = manifest["source"]
    split = manifest["split"]
    tok = manifest["tokenizer"]
    train_sh = manifest["shards"]["train"]
    val_sh = manifest["shards"]["val"]
    clean = manifest["cleaning"]

    return f"""# NEXUS-LLM Data Card

Generated from actual pipeline run statistics (do not hand-edit metrics).

## 1. Source & Licensing
- **Dataset:** `{src["dataset_name"]}` (config `{src["config_name"]}`, split `{src["split"]}`)
- **URL:** {src["dataset_url"]}
- **Revision:** `{src.get("revision") or "default/latest"}`
- **Date Accessed (UTC):** `{src["accessed_utc"]}`
- **License:** `{src["license_name"]}`
- **Terms of Use:** {src["terms_note"]}
- **Fields Used:** `text` (training corpus), `language` / `score` (optional filter metadata when present), `id` (local provenance key only)
- **Language & Domain:** English educational and explanatory web text

## 2. Corpus Statistics (Measured)
- **Raw records inspected:** {split["raw_seen"]}
- **Cleaned & deduplicated documents kept:** {split["kept_total"]}
- **Exact duplicates dropped:** {split["duplicates_dropped"]}
- **Rejection breakdown:** `{json.dumps(split["rejection_counts"])}`
- **Train documents:** {split["train_docs"]}
- **Validation documents:** {split["val_docs"]}
- **Train/Validation exact-overlap count:** {manifest["leakage_overlap_count"]}
- **Train tokens (`uint16`):** {train_sh["total_tokens"]}
- **Validation tokens (`uint16`):** {val_sh["total_tokens"]}

## 3. Cleaning & Splitting Configuration
- **Min / Max characters:** {clean["min_chars"]} / {clean["max_chars"]}
- **Max control-character ratio:** {clean["max_control_ratio"]}
- **Language filter:** `{clean["require_language"]}`
- **Deterministic split seed:** `{manifest["seed"]}` (val_fraction={manifest["val_fraction"]})

## 4. Tokenizer Summary
- **Algorithm:** `{tok["algorithm"]}` (`{tok["library"]}=={tok["library_version"]}`)
- **Measured vocabulary size:** {tok["vocab_size"]} (target: {tok["target_vocab_size"]})
- **Tokenizer SHA-256:** `{tok["tokenizer_sha256"]}`

## 5. Known Limitations & Biases
- FineWeb-Edu is web-sourced from Common Crawl and filtered by a synthetic classifier (`int_score >= 3`); individual documents may still contain factual errors, outdated claims, or unwanted web artifacts.
- Code and specialized formatted sources (e.g., mathematics/LaTeX) may be underrepresented compared to prose web articles.
- Raw corpus documents are not redistributed in Git; only manifests, code, and derived artifacts are tracked.

## 6. Attribution
> Lozhkov, Anton, Loubna Ben Allal, Leandro von Werra, and Thomas Wolf. *FineWeb-Edu: the Finest Collection of Educational Content*. 2024. https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu (ODC-By v1.0; subject to Common Crawl Terms of Use).
"""


def run_pipeline(
    source_type: str,
    output_dir: str | Path,
    tokenizer_dir: str | Path,
    manifest_path: str | Path,
    data_card_path: str | Path | None = None,
    input_jsonl: str | Path | None = None,
    max_raw_records: int = 1000,
    vocab_size: int = 8000,
    min_chars: int = 100,
    seed: int = 42,
    val_fraction: float = 0.05,
    tokens_per_shard: int = 2_000_000,
) -> dict[str, Any]:
    """Run deterministic cleaning, splitting, BPE training, sharding, and verification."""
    clean_cfg = CleanConfig(min_chars=min_chars)
    if source_type == "jsonl":
        if input_jsonl is None:
            raise ValueError("--input-jsonl is required when --source jsonl")
        spec = SourceSpec(
            dataset_name=f"local:{Path(input_jsonl).name}",
            config_name="local",
            split="train",
            max_raw_records=max_raw_records,
            license_name="local-fixture",
            terms_note="Local test/smoke fixture",
            dataset_url="local",
        )
        records = stream_jsonl(input_jsonl, max_records=max_raw_records)
    elif source_type == "fineweb-edu":
        spec = SourceSpec(max_raw_records=max_raw_records)
        records = stream_huggingface_dataset(spec)
    else:
        raise ValueError(f"Unsupported source_type: {source_type}")

    out_dir = Path(output_dir)
    split_res = prepare_cleaned_splits(
        records=records,
        output_dir=out_dir / "splits",
        clean_config=clean_cfg,
        seed=seed,
        val_fraction=val_fraction,
    )

    leakage = find_leakage(
        iter_jsonl_texts(split_res.train_path),
        iter_jsonl_texts(split_res.val_path),
    )
    if leakage != 0:
        raise RuntimeError(f"Train/validation leakage detected: {leakage} overlapping docs")

    train_hash = hashlib.sha256(Path(split_res.train_path).read_bytes()).hexdigest()
    tok_meta = train_bpe_tokenizer(
        texts=iter_jsonl_texts(split_res.train_path),
        output_dir=tokenizer_dir,
        vocab_size=vocab_size,
        corpus_manifest_hash=train_hash,
    )

    tok = load_tokenizer(Path(tokenizer_dir) / "tokenizer.json")
    eos_id = tok.token_to_id("<|eos|>")
    actual_vocab = tok.get_vocab_size()

    def _encode(text: str) -> list[int]:
        return tok.encode(text).ids

    train_shards = write_binary_shards(
        texts=iter_jsonl_texts(split_res.train_path),
        encode_fn=_encode,
        eos_token_id=eos_id,
        vocab_size=actual_vocab,
        output_dir=out_dir / "shards",
        split_name="train",
        tokens_per_shard=tokens_per_shard,
    )
    val_shards = write_binary_shards(
        texts=iter_jsonl_texts(split_res.val_path),
        encode_fn=_encode,
        eos_token_id=eos_id,
        vocab_size=actual_vocab,
        output_dir=out_dir / "shards",
        split_name="val",
        tokens_per_shard=tokens_per_shard,
    )

    manifest: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "val_fraction": val_fraction,
        "source": spec.to_metadata(),
        "cleaning": {
            "min_chars": clean_cfg.min_chars,
            "max_chars": clean_cfg.max_chars,
            "max_control_ratio": clean_cfg.max_control_ratio,
            "require_language": clean_cfg.require_language,
        },
        "split": split_result_to_dict(split_res),
        "leakage_overlap_count": leakage,
        "tokenizer": tok_meta,
        "shards": {"train": train_shards, "val": val_shards},
    }
    save_shard_manifest(manifest, manifest_path)

    if data_card_path is not None:
        card_target = Path(data_card_path)
        card_target.parent.mkdir(parents=True, exist_ok=True)
        card_target.write_text(render_data_card(manifest), encoding="utf-8")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and shard dataset for NEXUS-LLM.")
    parser.add_argument("--source", choices=["jsonl", "fineweb-edu"], default="jsonl")
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--tokenizer-dir", default="tokenizer/artifacts")
    parser.add_argument("--manifest-path", default="data/manifests/dataset_manifest.json")
    parser.add_argument("--data-card-path", default=None)
    parser.add_argument("--max-raw-records", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args()

    manifest = run_pipeline(
        source_type=args.source,
        output_dir=args.output_dir,
        tokenizer_dir=args.tokenizer_dir,
        manifest_path=args.manifest_path,
        data_card_path=args.data_card_path,
        input_jsonl=args.input_jsonl,
        max_raw_records=args.max_raw_records,
        vocab_size=args.vocab_size,
        min_chars=args.min_chars,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    print(json.dumps(manifest["shards"], indent=2))


if __name__ == "__main__":
    main()
