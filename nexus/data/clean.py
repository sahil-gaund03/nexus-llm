"""Deterministic text cleaning and quality filtering for NEXUS-LLM."""

import re
from dataclasses import dataclass

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_LINE_WS_RE = re.compile(r"[ \t]+\n")
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"skip to (?:main )?content|"
    r"join us on (?:facebook|twitter|instagram|linkedin)|"
    r"follow us on (?:facebook|twitter|instagram|youtube)|"
    r"subscribe to our newsletter|"
    r"(?:privacy|cookie) policy|"
    r"terms (?:and conditions|of use)|"
    r"all rights reserved\.?|"
    r"share this (?:article|page|post)|"
    r"menu\s*\|\s*search"
    r")\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CleanConfig:
    """Thresholds controlling deterministic document cleaning."""

    min_chars: int = 100
    max_chars: int = 50_000
    max_control_ratio: float = 0.01
    require_language: str | None = "en"
    min_edu_score: float | None = None
    exclude_audiences: tuple[str, ...] = ()
    strip_web_boilerplate: bool = False


def normalize_text(text: str, strip_boilerplate: bool = False) -> str:
    """Normalize line endings, excessive blank lines, and optional web nav boilerplate."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_boilerplate:
        lines = [
            line for line in normalized.split("\n") if not _BOILERPLATE_LINE_RE.match(line.strip())
        ]
        normalized = "\n".join(lines)
    normalized = _LINE_WS_RE.sub("\n", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _control_char_ratio(text: str) -> float:
    if not text:
        return 1.0
    # Allow standard whitespace (\n, \t); flag C0/C1 control chars and replacement char.
    bad = sum(1 for ch in text if (ord(ch) < 32 and ch not in ("\n", "\t")) or ch == "\ufffd")
    return bad / len(text)


def clean_record(
    record: dict,
    config: CleanConfig | None = None,
) -> tuple[str | None, str | None]:
    """Validate and clean a single raw record.

    Returns (cleaned_text, rejection_reason). Exactly one of the two is None.
    """
    cfg = config or CleanConfig()
    raw_text = record.get("text")
    if not isinstance(raw_text, str):
        return None, "missing_text"

    if cfg.require_language is not None:
        lang = record.get("language")
        if lang is not None and lang != cfg.require_language:
            return None, "wrong_language"

    if cfg.exclude_audiences:
        audience = record.get("audience")
        if audience is not None and str(audience) in cfg.exclude_audiences:
            return None, "excluded_audience"

    if cfg.min_edu_score is not None:
        score = record.get("score")
        if score is not None and float(score) < cfg.min_edu_score:
            return None, "low_edu_score"

    text = normalize_text(raw_text, strip_boilerplate=cfg.strip_web_boilerplate)
    if len(text) < cfg.min_chars:
        return None, "too_short"
    if len(text) > cfg.max_chars:
        return None, "too_long"
    if _control_char_ratio(text) > cfg.max_control_ratio:
        return None, "malformed_control_chars"

    return text, None
