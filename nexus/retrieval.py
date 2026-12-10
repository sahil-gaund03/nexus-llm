"""Lightweight pure-Python BM25 retriever for local STEM passage grounding."""

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "does",
        "do",
        "explain",
        "for",
        "from",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _tokenize_terms(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def snap_to_sentence_limit(text: str, max_chars: int = 750) -> str:
    """Truncate text cleanly at the last sentence boundary within `max_chars`."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[: max_chars + 1]
    last_end = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if last_end >= 120:
        return window[: last_end + 1].strip()
    if cleaned[max_chars - 1] in ".!?":
        return cleaned[:max_chars].strip()
    return ""


@dataclass(frozen=True)
class RetrievedPassage:
    """Scored passage returned by `BM25PassageRetriever`."""

    text: str
    score: float
    matched_terms: int


class BM25PassageRetriever:
    """Compact BM25 passage retriever requiring zero external search dependencies."""

    def __init__(
        self,
        passages: Iterable[str],
        k1: float = 1.5,
        b: float = 0.75,
        max_passage_chars: int = 750,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.passages: list[str] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for raw in passages:
            snapped = snap_to_sentence_limit(raw, max_chars=max_passage_chars)
            if len(snapped) < 80:
                continue
            terms = _tokenize_terms(snapped)
            if len(terms) < 5:
                continue
            self.passages.append(snapped)
            tf = Counter(terms)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(terms))
            self._df.update(tf.keys())

        self.num_docs = len(self.passages)
        self.avg_dl = (sum(self._doc_lens) / self.num_docs) if self.num_docs else 1.0
        self._postings: dict[str, list[int]] = {}
        for idx, tf in enumerate(self._doc_tfs):
            for term in tf:
                self._postings.setdefault(term, []).append(idx)

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        max_docs: int = 25_000,
        max_passage_chars: int = 750,
    ) -> "BM25PassageRetriever":
        """Build an in-memory BM25 index from Stage-1 cleaned JSONL documents."""
        passages: list[str] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= max_docs:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                txt = row.get("text") or row.get("response") or ""
                if txt:
                    # Index opening paragraphs where STEM definitions usually appear.
                    for para in txt.split("\n\n")[:2]:
                        if len(para.strip()) >= 80:
                            passages.append(para.strip())
        return cls(passages, max_passage_chars=max_passage_chars)

    def query(
        self,
        question: str,
        top_k: int = 1,
        min_matched_terms: int = 2,
    ) -> list[RetrievedPassage]:
        """Return top-k passages ordered by BM25 relevance score."""
        if self.num_docs == 0 or top_k <= 0:
            return []
        q_terms = list(dict.fromkeys(_tokenize_terms(question)))
        if not q_terms:
            return []

        scores: dict[int, float] = {}
        hits: Counter[int] = Counter()
        for term in q_terms:
            doc_ids = self._postings.get(term)
            if not doc_ids:
                continue
            df = len(doc_ids)
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for doc_id in doc_ids:
                tf = self._doc_tfs[doc_id][term]
                dl = self._doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * ((tf * (self.k1 + 1.0)) / denom)
                hits[doc_id] += 1

        ranked = [
            RetrievedPassage(
                text=self.passages[doc_id],
                score=round(score, 4),
                matched_terms=hits[doc_id],
            )
            for doc_id, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            if hits[doc_id] >= min_matched_terms
        ]
        return ranked[:top_k]
