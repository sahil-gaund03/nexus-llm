"""Custom ByteLevel BPE tokenizer training and loading utilities for NEXUS-LLM.

Trained strictly from scratch on the project's approved training split only (never on
validation data or pretrained tokenizer vocabularies). Saves both `tokenizer.json`
and `tokenizer_config.json` with SHA-256 provenance metadata.
"""

import argparse
import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tokenizers
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer

from nexus.data.shard import iter_jsonl_texts

SPECIAL_TOKENS: list[str] = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 8000,
    min_frequency: int = 2,
    corpus_manifest_hash: str | None = None,
) -> dict[str, Any]:
    """Train a UTF-8-safe ByteLevel BPE tokenizer from scratch and persist artifacts."""
    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be >= {len(SPECIAL_TOKENS) + 256} "
            "to fit special tokens and full byte alphabet"
        )

    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevelPreTokenizer.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    tokenizer.save(str(tok_path))

    special_token_ids = {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}
    config_meta: dict[str, Any] = {
        "algorithm": "byte_level_bpe",
        "library": "tokenizers",
        "library_version": tokenizers.__version__,
        "target_vocab_size": vocab_size,
        "vocab_size": tokenizer.get_vocab_size(),
        "min_frequency": min_frequency,
        "add_prefix_space": False,
        "special_tokens": {
            "pad": "<|pad|>",
            "unk": "<|unk|>",
            "bos": "<|bos|>",
            "eos": "<|eos|>",
        },
        "special_token_ids": special_token_ids,
        "corpus_manifest_hash": corpus_manifest_hash or "unrecorded",
        "tokenizer_sha256": sha256_file(tok_path),
        "trained_utc": datetime.now(UTC).isoformat(),
    }

    cfg_path = out / "tokenizer_config.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(config_meta, f, indent=2)

    return config_meta


def load_tokenizer(tokenizer_json_path: str | Path) -> Tokenizer:
    """Load a trained `tokenizer.json` artifact."""
    return Tokenizer.from_file(str(tokenizer_json_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NEXUS-LLM custom BPE tokenizer.")
    parser.add_argument("--train-jsonl", required=True, help="Cleaned training split JSONL.")
    parser.add_argument("--output-dir", required=True, help="Output directory for tokenizer.")
    parser.add_argument("--vocab-size", type=int, default=8000, help="Target vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimum merge frequency.")
    parser.add_argument("--manifest-hash", default=None, help="Training corpus hash/ID.")
    args = parser.parse_args()

    meta = train_bpe_tokenizer(
        texts=iter_jsonl_texts(args.train_jsonl),
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        corpus_manifest_hash=args.manifest_hash,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
