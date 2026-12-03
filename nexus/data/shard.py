"""Deterministic train/validation splitting and binary uint16 sharding."""

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexus.data.clean import CleanConfig, clean_record
from nexus.data.deduplicate import ExactDeduplicator, text_digest


@dataclass(frozen=True)
class SplitResult:
    """Summary statistics from deterministic streaming split + deduplication."""

    raw_seen: int
    kept_total: int
    train_docs: int
    val_docs: int
    duplicates_dropped: int
    rejection_counts: dict[str, int]
    train_path: str
    val_path: str


def assign_split(doc_key: str, seed: int = 42, val_fraction: float = 0.05) -> str:
    """Deterministically assign a document to 'train' or 'val' via keyed SHA-256."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    payload = f"{seed}:{doc_key}".encode()
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") / (1 << 64)
    return "val" if bucket < val_fraction else "train"


def prepare_cleaned_splits(
    records: Iterable[dict[str, Any]],
    output_dir: str | Path,
    clean_config: CleanConfig | None = None,
    seed: int = 42,
    val_fraction: float = 0.05,
    max_kept_docs: int | None = None,
) -> SplitResult:
    """Clean, deduplicate, and deterministically split records into train/val JSONL files.

    Splitting uses the normalized text digest so identical content never crosses splits,
    and writes line-delimited JSON without holding the full corpus in RAM.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"

    dedup = ExactDeduplicator(normalize_whitespace=True)
    rejection_counts: dict[str, int] = {}
    raw_seen = 0
    train_docs = 0
    val_docs = 0

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
    ):
        for record in records:
            raw_seen += 1
            cleaned, reason = clean_record(record, clean_config)
            if reason is not None or cleaned is None:
                key = reason or "unknown"
                rejection_counts[key] = rejection_counts.get(key, 0) + 1
                continue

            if dedup.is_duplicate(cleaned):
                continue

            digest_hex = text_digest(cleaned).hex()
            split = assign_split(digest_hex, seed=seed, val_fraction=val_fraction)
            payload = {"id": str(record.get("id", digest_hex)), "text": cleaned}
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            if split == "val":
                f_val.write(line)
                val_docs += 1
            else:
                f_train.write(line)
                train_docs += 1

            if max_kept_docs is not None and (train_docs + val_docs) >= max_kept_docs:
                break

    return SplitResult(
        raw_seen=raw_seen,
        kept_total=train_docs + val_docs,
        train_docs=train_docs,
        val_docs=val_docs,
        duplicates_dropped=dedup.duplicates_dropped,
        rejection_counts=rejection_counts,
        train_path=str(train_path),
        val_path=str(val_path),
    )


def iter_jsonl_texts(path: str | Path) -> Iterator[str]:
    """Stream the 'text' field from a cleaned split JSONL file."""
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)["text"]


def write_binary_shards(
    texts: Iterable[str],
    encode_fn: Any,
    eos_token_id: int,
    vocab_size: int,
    output_dir: str | Path,
    split_name: str,
    tokens_per_shard: int = 2_000_000,
) -> dict[str, Any]:
    """Tokenize documents into bounded uint16 binary shards with EOS separators."""
    if vocab_size > 65_535:
        raise ValueError(f"uint16 shards require vocab_size <= 65535, got {vocab_size}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard_paths: list[dict[str, Any]] = []
    buffer: list[int] = []
    shard_idx = 0
    total_tokens = 0
    doc_count = 0

    def _flush(buf: list[int]) -> None:
        nonlocal shard_idx
        if not buf:
            return
        arr = np.asarray(buf, dtype=np.uint16)
        filename = f"{split_name}_{shard_idx:04d}.bin"
        fpath = out / filename
        arr.tofile(fpath)
        shard_paths.append({"file": filename, "tokens": int(arr.size)})
        shard_idx += 1

    for text in texts:
        ids = encode_fn(text)
        if not ids:
            continue
        for tid in ids:
            if not 0 <= tid < vocab_size:
                raise ValueError(f"Token ID {tid} out of range [0, {vocab_size})")
        doc_count += 1
        buffer.extend(ids)
        buffer.append(eos_token_id)
        total_tokens += len(ids) + 1

        while len(buffer) >= tokens_per_shard:
            _flush(buffer[:tokens_per_shard])
            buffer = buffer[tokens_per_shard:]

    _flush(buffer)
    return {
        "split": split_name,
        "dtype": "uint16",
        "docs": doc_count,
        "total_tokens": total_tokens,
        "shards": shard_paths,
    }


def save_shard_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    """Persist dataset + shard provenance metadata as formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def split_result_to_dict(result: SplitResult) -> dict[str, Any]:
    """Convert SplitResult dataclass to a JSON-serializable dict."""
    return asdict(result)
