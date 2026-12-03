"""Streaming public corpus acquisition and local JSONL reader for NEXUS-LLM."""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SourceSpec:
    """Provenance specification for an input corpus stream."""

    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    config_name: str = "sample-10BT"
    split: str = "train"
    revision: str | None = None
    max_raw_records: int = 1000
    license_name: str = "ODC-By-1.0"
    terms_note: str = "Subject to ODC-By 1.0 attribution and Common Crawl Terms of Use"
    dataset_url: str = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"

    def to_metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data["accessed_utc"] = datetime.now(UTC).isoformat()
        return data


def stream_huggingface_dataset(spec: SourceSpec) -> Iterator[dict[str, Any]]:
    """Stream at most `spec.max_raw_records` records without downloading full shards."""
    from datasets import load_dataset

    ds = load_dataset(
        spec.dataset_name,
        name=spec.config_name,
        split=spec.split,
        revision=spec.revision,
        streaming=True,
    )
    for idx, record in enumerate(ds):
        if idx >= spec.max_raw_records:
            break
        yield dict(record)


def stream_jsonl(path: str | Path, max_records: int | None = None) -> Iterator[dict[str, Any]]:
    """Stream records from a local JSONL file (useful for smoke tests and offline runs)."""
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_records is not None and idx >= max_records:
                break
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)
