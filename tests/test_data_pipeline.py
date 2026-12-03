"""Unit and integration tests for NEXUS-LLM data cleaning, deduplication, and sharding."""

import json
from pathlib import Path

from nexus.data.clean import CleanConfig, clean_record
from nexus.data.dataset import ShardedTokenDataset
from nexus.data.deduplicate import ExactDeduplicator, find_leakage
from nexus.data.shard import (
    iter_jsonl_texts,
    prepare_cleaned_splits,
    write_binary_shards,
)
from scripts.validate_dataset import run_pipeline


def _make_fixture_records() -> list[dict]:
    topics = [
        "Photosynthesis allows green plants to convert sunlight, water, and carbon dioxide into glucose and oxygen.",
        "A computer network enables devices to communicate over wired or wireless links using standardized protocols.",
        "The water cycle circulates water through evaporation, condensation into clouds, precipitation, and runoff.",
        "Prime numbers are integers greater than one whose only positive divisors are one and themselves.",
        "Newton's law of universal gravitation models attraction proportional to mass and inversely to squared distance.",
        "An algorithm provides step-by-step deterministic instructions to transform inputs into desired outputs.",
        "Cellular respiration breaks down glucose molecules to produce ATP energy inside living eukaryotic cells.",
        "Electric circuits require a closed conductive loop, voltage source, and load to sustain current flow.",
        "Tectonic plates move slowly atop Earth's mantle, causing earthquakes, volcanoes, and mountain formation.",
        "Thermodynamics governs energy conservation, heat transfer, and entropy growth in physical systems.",
        "Binary representation encodes all digital data using sequences of zeros and ones inside computer memory.",
        "DNA stores hereditary biological instructions using four nucleotide bases arranged in a double helix.",
        "Probability theory quantifies uncertainty across random events using normalized sample spaces.",
        "Chemical bonding occurs when atoms share or transfer valence electrons to reach lower energy states.",
        "Sorting algorithms such as merge sort arrange collections in O(n log n) comparisons reliably.",
        "Atmospheric pressure decreases with altitude because fewer air molecules press down from above.",
        "Sound waves propagate as longitudinal mechanical vibrations through solids, liquids, and gases.",
        "Linear algebra studies vector spaces, matrices, and linear transformations central to machine learning.",
        "Ecosystems balance producers, consumers, and decomposers cycling matter and energy across food webs.",
        "Compilers translate high-level programming languages into machine-executable instructions safely.",
    ]
    records = [
        {"id": f"doc-{i}", "text": t, "language": "en", "score": 3.5} for i, t in enumerate(topics)
    ]
    # Add exact duplicate, whitespace duplicate, empty record, short record, wrong language, malformed record.
    records.append({"id": "dup-1", "text": topics[0], "language": "en", "score": 3.5})
    records.append({"id": "dup-ws", "text": "  " + topics[1].replace(" ", "  "), "language": "en"})
    records.append({"id": "empty", "text": "   \n\n  ", "language": "en"})
    records.append({"id": "short", "text": "Too short.", "language": "en"})
    records.append(
        {
            "id": "non-en",
            "text": "Ceci est un texte suffisamment long en français pour tester le filtre.",
            "language": "fr",
        }
    )
    records.append({"id": "bad-ctrl", "text": "\x00\x01\x02" * 50, "language": "en"})
    return records


def test_clean_record_filters() -> None:
    cfg = CleanConfig(min_chars=20, max_chars=200, require_language="en", min_edu_score=2.5)
    assert clean_record({"text": None}, cfg) == (None, "missing_text")
    assert clean_record({"text": "short"}, cfg) == (None, "too_short")
    assert clean_record({"text": "a" * 250}, cfg) == (None, "too_long")
    assert clean_record({"text": "valid enough text here", "language": "de"}, cfg) == (
        None,
        "wrong_language",
    )
    assert clean_record({"text": "valid enough text here", "score": 1.5}, cfg) == (
        None,
        "low_edu_score",
    )
    cleaned, reason = clean_record(
        {"text": "Hello there\r\n\r\n\r\nWorld   \nEnd", "language": "en"}, cfg
    )
    assert reason is None
    assert cleaned == "Hello there\n\nWorld\nEnd"


def test_deduplication_and_leakage_check() -> None:
    dedup = ExactDeduplicator()
    assert not dedup.is_duplicate("Alpha beta gamma.")
    assert dedup.is_duplicate("Alpha   beta\n gamma.")
    assert dedup.duplicates_dropped == 1
    assert find_leakage(["One two", "Three four"], ["One   two", "Five six"]) == 1


def test_deterministic_split_and_no_leakage(tmp_path: Path) -> None:
    records = _make_fixture_records()
    cfg = CleanConfig(min_chars=50)
    res1 = prepare_cleaned_splits(
        records, tmp_path / "run1", clean_config=cfg, seed=42, val_fraction=0.2
    )
    res2 = prepare_cleaned_splits(
        records, tmp_path / "run2", clean_config=cfg, seed=42, val_fraction=0.2
    )

    assert res1.kept_total == 20
    assert res1.train_docs == res2.train_docs
    assert res1.val_docs == res2.val_docs
    assert res1.duplicates_dropped == 2
    assert res1.train_docs > 0 and res1.val_docs > 0
    assert (tmp_path / "run1" / "train.jsonl").read_text(encoding="utf-8") == (
        tmp_path / "run2" / "train.jsonl"
    ).read_text(encoding="utf-8")
    assert (tmp_path / "run1" / "val.jsonl").read_text(encoding="utf-8") == (
        tmp_path / "run2" / "val.jsonl"
    ).read_text(encoding="utf-8")
    assert (
        find_leakage(
            iter_jsonl_texts(res1.train_path),
            iter_jsonl_texts(res1.val_path),
        )
        == 0
    )


def test_sharded_dataset_sequential_and_shift(tmp_path: Path) -> None:
    # Deterministic sequence [10, 11, 12, ...] across two small shards.
    texts = ["doc1", "doc2", "doc3"]
    counter = iter(range(10, 100))

    def fake_encode(_: str) -> list[int]:
        return [next(counter) for _ in range(15)]

    info = write_binary_shards(
        texts=texts,
        encode_fn=fake_encode,
        eos_token_id=3,
        vocab_size=500,
        output_dir=tmp_path,
        split_name="train",
        tokens_per_shard=24,
    )
    assert info["total_tokens"] == 48
    assert len(info["shards"]) == 2

    ds = ShardedTokenDataset([tmp_path / s["file"] for s in info["shards"]], context_length=8)
    assert len(ds) > 0
    x, y = ds[0]
    assert x.shape == (8,)
    assert y.shape == (8,)
    assert (y[:-1] == x[1:]).all()


def test_end_to_end_pipeline_fixture(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fixture.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in _make_fixture_records():
            f.write(json.dumps(rec) + "\n")

    manifest_path = tmp_path / "manifest.json"
    data_card_path = tmp_path / "DATA_CARD.md"
    manifest = run_pipeline(
        source_type="jsonl",
        input_jsonl=jsonl_path,
        output_dir=tmp_path / "processed",
        tokenizer_dir=tmp_path / "tok",
        manifest_path=manifest_path,
        data_card_path=data_card_path,
        max_raw_records=100,
        vocab_size=350,
        min_chars=50,
        seed=42,
        val_fraction=0.2,
    )
    assert manifest["leakage_overlap_count"] == 0
    assert manifest["shards"]["train"]["total_tokens"] > 0
    assert manifest["shards"]["val"]["total_tokens"] > 0
    assert manifest_path.is_file()
    card_text = data_card_path.read_text(encoding="utf-8")
    assert "Train/Validation exact-overlap count:** 0" in card_text
