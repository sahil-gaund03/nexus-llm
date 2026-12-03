"""Unit tests for NEXUS-LLM custom ByteLevel BPE tokenizer."""

import json
from pathlib import Path

import pytest

from tokenizer.train_tokenizer import SPECIAL_TOKENS, load_tokenizer, train_bpe_tokenizer

SAMPLE_TEXTS = [
    "Photosynthesis converts light energy into chemical energy in plants and algae.",
    "A computer network connects nodes to share resources and exchange data packets.",
    "The water cycle describes evaporation, condensation, and precipitation on Earth.",
    "In mathematics, a prime number is an integer greater than 1 with two divisors.",
    "Gravity is a fundamental interaction that causes mutual attraction between masses.",
    "An algorithm is a finite sequence of rigorous instructions used to solve problems.",
]


def test_train_and_round_trip(tmp_path: Path) -> None:
    meta = train_bpe_tokenizer(
        texts=SAMPLE_TEXTS,
        output_dir=tmp_path,
        vocab_size=320,
        min_frequency=1,
        corpus_manifest_hash="test-hash",
    )
    assert meta["vocab_size"] <= 320
    assert (tmp_path / "tokenizer.json").is_file()
    assert (tmp_path / "tokenizer_config.json").is_file()

    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["corpus_manifest_hash"] == "test-hash"
    assert len(cfg["tokenizer_sha256"]) == 64

    tok = load_tokenizer(tmp_path / "tokenizer.json")
    for s in SPECIAL_TOKENS:
        assert tok.token_to_id(s) is not None

    cases = [
        "Photosynthesis is essential for plant growth.",
        "Punctuation: (a + b) * [c - d] = 42! Really? Yes; indeed.",
        "Whitespace:   two spaces,\ttab,\n\nand double newline.",
        "Unicode: Café, naïve, π ≈ 3.14159, Δx → 0, 🧪.",
        "",
    ]
    for text in cases:
        encoded = tok.encode(text)
        assert all(0 <= tid < tok.get_vocab_size() for tid in encoded.ids)
        assert tok.decode(encoded.ids, skip_special_tokens=False) == text


def test_vocab_size_too_small_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        train_bpe_tokenizer(SAMPLE_TEXTS, tmp_path, vocab_size=100)
