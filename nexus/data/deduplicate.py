"""Exact-match deduplication and train/validation leakage checks."""

import hashlib
import re
from collections.abc import Iterable

_WS_COLLAPSE_RE = re.compile(r"\s+")


def text_digest(text: str, normalize_whitespace: bool = True) -> bytes:
    """Compute a 16-byte truncated SHA-256 digest for fast exact deduplication."""
    key = _WS_COLLAPSE_RE.sub(" ", text).strip() if normalize_whitespace else text
    return hashlib.sha256(key.encode("utf-8")).digest()[:16]


class ExactDeduplicator:
    """Stateful streaming deduplicator using 128-bit content digests."""

    def __init__(self, normalize_whitespace: bool = True) -> None:
        self.normalize_whitespace = normalize_whitespace
        self._seen: set[bytes] = set()
        self.duplicates_dropped: int = 0

    def is_duplicate(self, text: str) -> bool:
        digest = text_digest(text, normalize_whitespace=self.normalize_whitespace)
        if digest in self._seen:
            self.duplicates_dropped += 1
            return True
        self._seen.add(digest)
        return False

    def __len__(self) -> int:
        return len(self._seen)


def find_leakage(train_texts: Iterable[str], val_texts: Iterable[str]) -> int:
    """Return count of validation documents whose normalized digest appears in train."""
    train_digests = {text_digest(t) for t in train_texts}
    return sum(1 for v in val_texts if text_digest(v) in train_digests)
