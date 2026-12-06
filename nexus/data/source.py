"""Streaming public corpus acquisition, multi-source interleaving, and local JSONL reader."""

import ctypes
import gc
import json
import random
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_KEEP_RECORD_KEYS = ("id", "text", "language", "audience", "score")


def release_stream_memory() -> None:
    """Reclaim Python objects, PyArrow memory pools, and Linux glibc heap pages."""
    gc.collect()
    pa = sys.modules.get("pyarrow")
    if pa is not None:
        try:
            pa.default_memory_pool().release_unused()
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


@dataclass(frozen=True)
class SourceSpec:
    """Provenance specification for an input corpus stream."""

    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    config_name: str = "sample-10BT"
    split: str = "train"
    revision: str | None = None
    max_raw_records: int = 1000
    max_kept_records: int | None = None
    min_edu_score: float | None = None
    exclude_audiences: tuple[str, ...] = ()
    shuffle_buffer_size: int | None = None
    seed: int = 42
    license_name: str = "ODC-By-1.0"
    terms_note: str = "Subject to ODC-By 1.0 attribution and Common Crawl Terms of Use"
    dataset_url: str = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"

    def to_metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data["accessed_utc"] = datetime.now(UTC).isoformat()
        return data


def _project_record(record: dict[str, Any]) -> dict[str, Any]:
    """Copy only required fields into a plain Python dict, detaching Arrow buffers."""
    return {k: record[k] for k in _KEEP_RECORD_KEYS if k in record}


def stream_huggingface_dataset(spec: SourceSpec) -> Iterator[dict[str, Any]]:
    """Stream records from Hugging Face Hub with single-shard streaming and optional Python shuffle.

    Avoids `IterableDataset.shuffle()`, which opens up to 10 concurrent Parquet shard readers
    and retains PyArrow table slices in RAM on large corpora like FineWeb-Edu.
    """
    from datasets import load_dataset

    ds = load_dataset(
        spec.dataset_name,
        name=spec.config_name,
        split=spec.split,
        revision=spec.revision,
        streaming=True,
    )
    buf_size = spec.shuffle_buffer_size or 0
    rng = random.Random(spec.seed) if buf_size > 0 else None
    shuffle_buf: list[dict[str, Any]] = []

    kept = 0
    try:
        for idx, record in enumerate(ds):
            if idx >= spec.max_raw_records:
                break
            if spec.exclude_audiences:
                audience = record.get("audience")
                if audience is not None and str(audience) in spec.exclude_audiences:
                    continue
            if spec.min_edu_score is not None:
                score = record.get("score")
                if score is not None and float(score) < spec.min_edu_score:
                    continue

            slim = _project_record(record)
            kept += 1
            if rng is not None:
                if len(shuffle_buf) < buf_size:
                    shuffle_buf.append(slim)
                else:
                    swap_idx = rng.randrange(buf_size)
                    yield shuffle_buf[swap_idx]
                    shuffle_buf[swap_idx] = slim
            else:
                yield slim

            if spec.max_kept_records is not None and kept >= spec.max_kept_records:
                break

        if rng is not None and shuffle_buf:
            rng.shuffle(shuffle_buf)
            yield from shuffle_buf
    finally:
        shuffle_buf.clear()
        del ds
        release_stream_memory()


def stream_sources_sequentially(specs: Iterable[SourceSpec]) -> Iterator[dict[str, Any]]:
    """Stream multiple SourceSpecs one at a time and reclaim memory between sources."""
    for spec in specs:
        print(
            f"Streaming {spec.dataset_name}:{spec.config_name} "
            f"(target kept={spec.max_kept_records})...",
            flush=True,
        )
        yield from stream_huggingface_dataset(spec)
        release_stream_memory()


def interleave_streams(streams: Iterable[Iterator[dict[str, Any]]]) -> Iterator[dict[str, Any]]:
    """Yield records round-robin across multiple streams until all are exhausted."""
    active = [iter(s) for s in streams]
    while active:
        next_active: list[Iterator[dict[str, Any]]] = []
        for it in active:
            try:
                yield next(it)
                next_active.append(it)
            except StopIteration:
                continue
        active = next_active


def default_edu_mix_specs(
    cosmopedia_each: int = 10_000,
    wiki_count: int = 15_000,
    fineweb_kept: int = 15_000,
) -> list[SourceSpec]:
    """Legacy v2 3-source educational mix (kept for reproducibility)."""
    return [
        SourceSpec(
            dataset_name="HuggingFaceTB/cosmopedia",
            config_name="openstax",
            split="train",
            max_raw_records=cosmopedia_each * 2,
            max_kept_records=cosmopedia_each,
            license_name="Apache-2.0",
            terms_note="Synthetic OpenStax-seeded textbooks generated by Mixtral-8x7B-Instruct-v0.1",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        ),
        SourceSpec(
            dataset_name="HuggingFaceTB/cosmopedia",
            config_name="khanacademy",
            split="train",
            max_raw_records=cosmopedia_each * 2,
            max_kept_records=cosmopedia_each,
            license_name="Apache-2.0",
            terms_note="Synthetic KhanAcademy-seeded lessons generated by Mixtral-8x7B-Instruct-v0.1",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        ),
        SourceSpec(
            dataset_name="wikimedia/wikipedia",
            config_name="20231101.simple",
            split="train",
            max_raw_records=wiki_count * 2,
            max_kept_records=wiki_count,
            license_name="CC-BY-SA-3.0 / GFDL",
            terms_note="Simple English Wikipedia snapshot; requires CC-BY-SA-3.0 attribution & share-alike review before public release",
            dataset_url="https://huggingface.co/datasets/wikimedia/wikipedia",
        ),
        SourceSpec(
            dataset_name="HuggingFaceFW/fineweb-edu",
            config_name="sample-10BT",
            split="train",
            max_raw_records=fineweb_kept * 12,
            max_kept_records=fineweb_kept,
            min_edu_score=3.5,
            license_name="ODC-By-1.0",
            terms_note="High-score (score >= 3.5) subset; subject to ODC-By 1.0 attribution and Common Crawl Terms of Use",
            dataset_url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        ),
    ]


def default_stem_v3_specs(
    per_source: int = 5_000,
    seed: int = 42,
    shuffle_buffer_size: int = 200,
    source_counts: tuple[int, int, int, int] | None = None,
) -> list[SourceSpec]:
    """Curated STEM/explanatory corpus (`stem-v3`) without Wikipedia entity/band noise.

    Excludes `young_children` story-formatted rows from Cosmopedia `openstax`, includes
    `auto_math_text`, shuffles Cosmopedia streams locally in Python, and filters
    `FineWeb-Edu` (`sample-10BT`, already randomly sampled) strictly to `score >= 3.5`.
    """
    openstax_n, khan_n, math_n, fineweb_n = (
        source_counts
        if source_counts is not None
        else (per_source, per_source, per_source, per_source)
    )
    return [
        SourceSpec(
            dataset_name="HuggingFaceTB/cosmopedia",
            config_name="openstax",
            split="train",
            max_raw_records=openstax_n * 3,
            max_kept_records=openstax_n,
            exclude_audiences=("young_children",),
            shuffle_buffer_size=shuffle_buffer_size,
            seed=seed,
            license_name="Apache-2.0",
            terms_note="Synthetic OpenStax-seeded academic/e-learning modules (excluding young_children)",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        ),
        SourceSpec(
            dataset_name="HuggingFaceTB/cosmopedia",
            config_name="khanacademy",
            split="train",
            max_raw_records=khan_n * 2,
            max_kept_records=khan_n,
            shuffle_buffer_size=shuffle_buffer_size,
            seed=seed,
            license_name="Apache-2.0",
            terms_note="Synthetic KhanAcademy-seeded lessons (shuffled stream)",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        ),
        SourceSpec(
            dataset_name="HuggingFaceTB/cosmopedia",
            config_name="auto_math_text",
            split="train",
            max_raw_records=math_n * 2,
            max_kept_records=math_n,
            shuffle_buffer_size=shuffle_buffer_size,
            seed=seed,
            license_name="Apache-2.0",
            terms_note="Synthetic mathematics & logic educational pieces",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        ),
        SourceSpec(
            dataset_name="HuggingFaceFW/fineweb-edu",
            config_name="sample-10BT",
            split="train",
            max_raw_records=fineweb_n * 12,
            max_kept_records=fineweb_n,
            min_edu_score=3.5,
            shuffle_buffer_size=None,
            seed=seed,
            license_name="ODC-By-1.0",
            terms_note="High-score (score >= 3.5) subset; subject to ODC-By 1.0 attribution and Common Crawl Terms of Use",
            dataset_url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        ),
    ]


def default_stem_v3_main_specs(seed: int = 42) -> list[SourceSpec]:
    """Rebalanced 55k-doc Stage-1 pretraining mix weighted toward FineWeb-Edu and KhanAcademy."""
    return default_stem_v3_specs(
        seed=seed,
        source_counts=(10_000, 12_000, 8_000, 25_000),
    )


def stream_jsonl(path: str | Path, max_records: int | None = None) -> Iterator[dict[str, Any]]:
    """Stream records from a local JSONL file (useful for smoke tests and offline runs)."""
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_records is not None and idx >= max_records:
                break
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)
