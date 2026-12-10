"""Unit tests for the pure-Python local BM25 STEM retriever."""

import json
from pathlib import Path

from nexus.retrieval import BM25PassageRetriever, snap_to_sentence_limit


def test_snap_to_sentence_limit_clean_boundary() -> None:
    text = (
        "Photosynthesis converts light energy into chemical energy inside chloroplasts. "
        "Plants absorb water through roots and carbon dioxide through stomata. "
        "This third sentence pushes the string well past the short character limit for testing."
    )
    snapped = snap_to_sentence_limit(text, max_chars=165)
    assert snapped.endswith(".")
    assert "third sentence" not in snapped
    assert snap_to_sentence_limit("word " * 100, max_chars=150) == ""


def test_bm25_passage_retriever_ranks_relevant_stem_passage(tmp_path: Path) -> None:
    docs = [
        {
            "text": (
                "Photosynthesis is the biological process by which green plants convert sunlight, "
                "water, and carbon dioxide into glucose and oxygen inside chloroplasts.\n\n"
                "Chlorophyll absorbs red and blue wavelengths of light efficiently."
            )
        },
        {
            "text": (
                "Random access memory (RAM) is volatile primary memory used by a CPU for active "
                "programs, whereas solid-state storage preserves data persistently without power."
            )
        },
        {
            "text": (
                "Binary search repeatedly halves a sorted array to locate a target value in "
                "logarithmic O(log n) worst-case time complexity."
            )
        },
    ]
    jsonl = tmp_path / "stem.jsonl"
    jsonl.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    retriever = BM25PassageRetriever.from_jsonl(jsonl)
    hits_ram = retriever.query("Explain the difference between RAM and storage.", top_k=1)
    assert len(hits_ram) == 1
    assert "volatile primary memory" in hits_ram[0].text

    hits_bs = retriever.query("How does binary search work?", top_k=1)
    assert len(hits_bs) == 1
    assert "sorted array" in hits_bs[0].text
