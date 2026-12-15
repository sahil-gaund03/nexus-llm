"""Educational Q&A Supervised Fine-Tuning (SFT) curation and loss-masked dataset."""

import json
import math
import random
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from nexus.data.clean import normalize_text
from nexus.data.deduplicate import ExactDeduplicator, text_digest
from nexus.data.shard import assign_split
from nexus.data.source import SourceSpec, release_stream_memory
from nexus.retrieval import BM25PassageRetriever, snap_to_sentence_limit
from tokenizer.train_tokenizer import load_tokenizer, sha256_file

_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_GSM8K_FINAL_RE = re.compile(r"\n*####\s*(.+)$")
_CODE_FENCE_OPEN_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?")
_FENCE_TAG_RE = re.compile(r"```([a-zA-Z0-9_+-]*)")
_UNTAGGED_MULTILINE_FENCE_RE = re.compile(r"```\s*\n[^\n]*\n[\s\S]*?```")
_PLAIN_TEXT_FENCE_TAGS = frozenset({"text", "plaintext", "txt"})
_PROGRAMMING_SYNTAX_RE = re.compile(
    r"(?m)^\s*(?:def\s+[a-zA-Z_]\w*\s*\(|class\s+[a-zA-Z_]\w*\s*[:(]|"
    r"import\s+[a-zA-Z_][\w.]*(?:\s+as\s+\w+)?(?:\s*$|\s*;|\s*,)|"
    r"from\s+[a-zA-Z_][\w.]*\s+import\b|#!/usr/bin|#!/bin/|#include\s*<)|"
    r"\bdef\s+[a-zA-Z_]\w*\s*\([^)]*\)\s*:|"
    r"\bimport\s+[a-zA-Z_][\w.]*\s+as\s+[a-zA-Z_]\w*|"
    r"\bfrom\s+[a-zA-Z_][\w.]*\s+import\s+[a-zA-Z_*]|"
    r"\bclass\s+[A-Z_]\w*\s*[:(]|"
    r"\bSELECT\s+(?:\*|[\w.,\s]+)\s+FROM\s+[a-zA-Z_]\w*|"
    r"\b(?:INSERT\s+INTO|CREATE\s+TABLE|ALTER\s+TABLE|DROP\s+TABLE)\b|"
    r"\b(?:function\s+[a-zA-Z_]\w*\s*\(|console\.log\s*\(|System\.out\.println\s*\(|"
    r"public\s+(?:static\s+)?(?:void|class|int|String)\b)|"
    r"=>\s*\{"
)
_FILLER_PREFIX_RE = re.compile(
    r"^(?:sure|certainly|of course|great question|absolutely)[!,.: ]+",
    re.IGNORECASE,
)
_CURATED_PREAMBLE_PATTERNS = (
    _FILLER_PREFIX_RE,
    re.compile(
        r"^(?:thank you for asking|thanks for asking|that(?:'s| is) a great question|good question)[!,.: ]+",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:i(?:'d| would) be (?:happy|glad|delighted) to (?:help|explain|assist|answer)[^.!?\n]*[.!: ]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:i can (?:certainly |definitely |happily )?(?:help|explain|assist)(?: (?:you )?with that)?[.!: ]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:let(?:'s| me) (?:break (?:this|that|it) down|explore (?:this|that)|explain(?: this| that)?|take a look)[.:! ]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:here(?:'s| is) (?:a |an |the )?(?:clear |brief |detailed |concise |step-by-step )?"
        r"(?:explanation|answer|breakdown|overview|summary)(?: of [^:\n]{1,60})?[:.! ]+)",
        re.IGNORECASE,
    ),
)
_META_REFUSAL_RE = re.compile(
    r"\b(?:as an ai(?: language model)?|as an artificial intelligence|as a (?:large )?language model|"
    r"i(?:'m| am) an ai\b|i(?:'m| am) a language model|"
    r"i (?:cannot|can't|am unable to|do not have access to|don't have access to) "
    r"(?:access |browse |provide |answer |verify |real-time)|"
    r"my knowledge cutoff)\b|"
    r"^(?:i(?:'m| am) sorry,? but i (?:cannot|can't)|i apologize,? but i (?:cannot|can't))\b",
    re.IGNORECASE,
)
_TRAILING_FOLLOWUP_RE = re.compile(
    r"(?:would you like|let me know if|feel free to ask|"
    r"do you have any (?:other |further |more )?questions|"
    r"if you have any (?:other |further |more )?questions|"
    r"if you(?:'d| would) like (?:me to|more|further|additional))",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_TOKEN_WITH_DECIMALS_RE = re.compile(r"\d+(?:\.\d+)?|[a-z0-9]+")
_CANON_NON_MATH_PUNCT_RE = re.compile(r"[^a-z0-9+\-*/=^<>%.\s]")
_CANON_DOT_NOT_DECIMAL_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")
_CANON_MATH_OP_RE = re.compile(r"([+\-*/=^<>%])")
_WS_RE = re.compile(r"\s+")
_SFT_SMOLTALK_CATEGORIES = frozenset({"information-seeking", "reasoning", "math", "data-analysis"})
_CURATED_SMOLTALK_CATEGORIES = frozenset({"information-seeking", "reasoning", "math"})
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in",
        "into", "is", "it", "its", "many", "may", "me", "might", "more", "most", "much",
        "must", "my", "no", "not", "of", "on", "or", "our", "out", "please", "should",
        "so", "some", "such", "tell", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "those", "to", "us", "was", "we", "were",
        "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would",
        "you", "your",
    }
)


def format_sft_prompt(question: str, context: str | None = None) -> str:
    """Build a seam-invariant SFT prompt matching ByteLevel(add_prefix_space=False)."""
    q_clean = question.strip()
    if context is not None and context.strip():
        return f"Context: {context.strip()}\nQuestion: {q_clean}\nAnswer:"
    return f"Question: {q_clean}\nAnswer:"


_BINARY_OP_SPACE_RE = re.compile(r"(?<=[\w)])([+\-*/])(?=[\w(])")
_PRECEDING_EQ_RE = re.compile(r"=\s*(?:[$€£]\s*)?$")


def _format_calc_expr(expr: str) -> str:
    return _WS_RE.sub(" ", _BINARY_OP_SPACE_RE.sub(r" \1 ", expr.strip())).strip()


def _expand_solitary_calc_tags(text: str) -> str:
    """Expand solitary `<<expr=val>>` tags while stripping redundant `=[ws][currency]<<expr=val>>` tags."""
    out: list[str] = []
    cursor = 0
    for match in _CALC_TAG_RE.finditer(text):
        start, end = match.span()
        tag = match.group(0)[2:-2]
        if "=" not in tag:
            out.append(text[cursor:start])
            cursor = end
            continue
        expr_raw, val_raw = tag.split("=", 1)
        expr_fmt = _format_calc_expr(expr_raw)
        val = val_raw.strip()
        prev_line = text[:start].rsplit("\n", 1)[-1]
        if _PRECEDING_EQ_RE.search(prev_line):
            out.append(text[cursor:start])
            cursor = end
            continue

        segment = text[cursor:start]
        after = text[end:]
        if val and prev_line.rstrip().endswith("$") and after.startswith(val):
            dollar_idx = segment.rfind("$")
            if dollar_idx != -1:
                out.append(segment[:dollar_idx])
                out.append(f"{expr_fmt} = ${val}")
                cursor = end + len(val)
                continue
        if val and after.startswith(val):
            out.append(segment)
            out.append(f"{expr_fmt} = ")
            cursor = end
            continue
        out.append(segment)
        eq_note = f"({expr_fmt} = {val})" if val else f"({expr_fmt})"
        pad_left = " " if segment and not segment[-1].isspace() else ""
        pad_right = " " if after and not after[0].isspace() else ""
        out.append(f"{pad_left}{eq_note}{pad_right}")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def clean_gsm8k_answer(text: str, preserve_solitary_calc: bool = False) -> str:
    """Strip or expand GSM8K calculator tags (`<<...>>`) and normalize final answer marker."""
    cleaned = _expand_solitary_calc_tags(text) if preserve_solitary_calc else _CALC_TAG_RE.sub("", text)
    cleaned = _GSM8K_FINAL_RE.sub(r"\n\nFinal Answer: \1", cleaned)
    return normalize_text(cleaned, strip_boilerplate=False)


def _strip_code_fences(text: str) -> str:
    stripped = _CODE_FENCE_OPEN_RE.sub("", text).replace("```", "")
    return stripped


def _strip_filler_prefix(text: str) -> str:
    cleaned = _FILLER_PREFIX_RE.sub("", text).strip()
    return cleaned[0].upper() + cleaned[1:] if len(cleaned) > 1 else cleaned


def _strip_curated_preambles(text: str) -> str:
    cleaned = text.strip()
    for _ in range(3):
        updated = cleaned
        for pat in _CURATED_PREAMBLE_PATTERNS:
            updated = pat.sub("", updated).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned[0].upper() + cleaned[1:] if len(cleaned) > 1 else cleaned


def _has_programming_code(text: str) -> bool:
    for match in _FENCE_TAG_RE.finditer(text):
        tag = match.group(1).strip().lower()
        if tag and tag not in _PLAIN_TEXT_FENCE_TAGS:
            return True
    if _UNTAGGED_MULTILINE_FENCE_RE.search(text):
        return True
    return bool(_PROGRAMMING_SYNTAX_RE.search(text))


def _is_meta_refusal(text: str) -> bool:
    return bool(_META_REFUSAL_RE.search(text))


def _has_trailing_followup(text: str) -> bool:
    stripped = text.rstrip()
    if stripped.endswith("?"):
        return True
    tail = stripped[-220:] if len(stripped) > 220 else stripped
    return bool(_TRAILING_FOLLOWUP_RE.search(tail))


def _normalized_words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def canonicalize_question_key(text: str) -> str:
    """Normalize case, quotes, punctuation, and whitespace while preserving decimals and math operators."""
    s = text.lower().replace("−", "-")
    for qch in ("'", '"', "’", "‘", "“", "”", "`"):
        s = s.replace(qch, "")
    s = _CANON_DOT_NOT_DECIMAL_RE.sub(" ", s)
    s = _CANON_NON_MATH_PUNCT_RE.sub(" ", s)
    s = _CANON_MATH_OP_RE.sub(r" \1 ", s)
    return _WS_RE.sub(" ", s).strip()


def _stem_word(word: str) -> str:
    if len(word) <= 3 or word[0].isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ied") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("ly") and len(word) > 4:
        return word[:-2]
    if word.endswith("es") and len(word) > 4 and word.endswith(("shes", "ches", "xes", "zes", "sses")):
        return word[:-2]
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _content_stems(text: str) -> frozenset[str]:
    tokens = _TOKEN_WITH_DECIMALS_RE.findall(text.lower())
    return frozenset(_stem_word(t) for t in tokens if t not in _STOPWORDS)


_QUESTION_LEAD_RE = re.compile(r"^(?:what (?:is|are|was|were) (?:the |a |an )?)")


class _QuestionDecontaminator:
    """Token-indexed question-only decontamination matcher against tagged eval prompts."""

    def __init__(
        self,
        tagged_prompts: Iterable[tuple[str, Iterable[str]]],
        jaccard_threshold: float = 0.60,
        min_phrase_chars: int = 16,
        min_subset_stems: int = 4,
        min_subset_coverage: float = 0.45,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.min_phrase_chars = min_phrase_chars
        self.min_subset_stems = min_subset_stems
        self.min_subset_coverage = min_subset_coverage
        self.entries: list[tuple[str, str, tuple[str, ...], frozenset[str]]] = []
        self.exact_map: dict[str, int] = {}
        self.anchor_index: dict[str, list[int]] = defaultdict(list)
        self.stem_index: dict[str, list[int]] = defaultdict(list)

        for eval_source, prompts in tagged_prompts:
            for raw in prompts:
                if not isinstance(raw, str):
                    continue
                canon = canonicalize_question_key(raw)
                stems = _content_stems(raw)
                if not canon and not stems:
                    continue
                phrases: list[str] = []
                if len(canon) >= self.min_phrase_chars:
                    phrases.append(canon)
                core = _QUESTION_LEAD_RE.sub("", canon).strip()
                if core and core != canon and len(core) >= self.min_phrase_chars:
                    phrases.append(core)
                idx = len(self.entries)
                self.entries.append((eval_source, raw, tuple(phrases), stems))
                if canon and canon not in self.exact_map:
                    self.exact_map[canon] = idx
                for phrase in phrases:
                    self.anchor_index[phrase[4:10]].append(idx)
                for st in stems:
                    self.stem_index[st].append(idx)

    def __bool__(self) -> bool:
        return bool(self.entries)

    def match(self, question: str) -> tuple[str, str, str] | None:
        """Return `(eval_source, matched_prompt, reason)` if `question` overlaps an eval prompt."""
        if not self.entries:
            return None
        q_canon = canonicalize_question_key(question)
        if q_canon in self.exact_map:
            eval_source, raw, _, _ = self.entries[self.exact_map[q_canon]]
            return eval_source, raw, "exact_canonical"

        if len(q_canon) >= self.min_phrase_chars and self.anchor_index:
            seen_cand: set[int] = set()
            for i in range(len(q_canon) - 5):
                for idx in self.anchor_index.get(q_canon[i : i + 6], ()):
                    if idx in seen_cand:
                        continue
                    seen_cand.add(idx)
                    eval_source, raw, phrases, _ = self.entries[idx]
                    if any(phrase in q_canon for phrase in phrases):
                        return eval_source, raw, "canonical_phrase"

        q_stems = _content_stems(question)
        if not q_stems:
            return None
        overlap_counts: dict[int, int] = defaultdict(int)
        for st in q_stems:
            for idx in self.stem_index.get(st, ()):
                overlap_counts[idx] += 1

        for idx, inter in overlap_counts.items():
            eval_source, raw, _, ref_stems = self.entries[idx]
            union = len(q_stems) + len(ref_stems) - inter
            if union > 0 and (inter / union) >= self.jaccard_threshold:
                return eval_source, raw, "content_jaccard"
            if (
                len(ref_stems) >= self.min_subset_stems
                and inter == len(ref_stems)
                and (len(ref_stems) / len(q_stems)) >= self.min_subset_coverage
            ):
                return eval_source, raw, "content_subset"
        return None


def is_contaminated_question(
    question: str,
    eval_prompts: Iterable[str] | list[tuple[str, set[str]]],
    jaccard_threshold: float = 0.60,
) -> bool:
    """Return True if `question` matches or overlaps any held-out eval question."""
    prompts_list = list(eval_prompts)
    if not prompts_list:
        return False
    if isinstance(prompts_list[0], tuple):
        return _is_decontaminated(question, prompts_list, jaccard_threshold=jaccard_threshold)
    matcher = _QuestionDecontaminator(
        [("eval", prompts_list)],
        jaccard_threshold=jaccard_threshold,
    )
    return matcher.match(question) is not None


def _is_decontaminated(
    question: str,
    eval_prompts: list[tuple[str, set[str]]],
    jaccard_threshold: float = 0.70,
) -> bool:
    """Return True if `question` matches or overlaps held-out eval prompts (legacy alias)."""
    q_norm = " ".join(_WORD_RE.findall(question.lower()))
    q_words = set(q_norm.split())
    if not q_words:
        return False
    for norm_ref, ref_words in eval_prompts:
        if not ref_words:
            continue
        if len(norm_ref) >= 12 and norm_ref in q_norm:
            return True
        inter = len(q_words & ref_words)
        if inter == 0:
            continue
        union = len(q_words | ref_words)
        if union > 0 and (inter / union) >= jaccard_threshold:
            return True
    return False


def load_benchmark_qa_questions(benchmark_json_path: str | Path) -> list[str]:
    """Load `qa_items[*]['question']` from a diagnostic benchmark JSON file."""
    path = Path(benchmark_json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        str(item["question"])
        for item in data.get("qa_items", [])
        if isinstance(item, dict) and isinstance(item.get("question"), str)
    ]


def load_gsm8k_test_questions(max_samples: int | None = None) -> list[str]:
    """Stream `openai/gsm8k` (`main`, split=`test`) questions for decontamination."""
    questions: list[str] = []
    for idx, row in enumerate(_stream_hf_records("openai/gsm8k", "main", "test", shuffle_buffer_size=0)):
        if max_samples is not None and idx >= max_samples:
            break
        q = row.get("question")
        if isinstance(q, str) and q.strip():
            questions.append(q)
    return questions


def parse_smoltalk_category_targets(spec: str | dict[str, int] | None) -> dict[str, int] | None:
    """Parse `--smoltalk-category-targets` (e.g. `information-seeking=2000,reasoning=1200,math=1000`)."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        parsed: dict[str, int] = {}
        for k, v in spec.items():
            key = str(k).strip()
            val = int(v)
            if not key or val < 0:
                raise ValueError(f"Invalid category target entry: {k}={v}")
            parsed[key] = val
        return parsed
    text = spec.strip()
    if not text:
        return None
    parsed = {}
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected category=count in smoltalk category targets, got {item!r}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        val = int(raw_val.strip())
        if not key or val < 0:
            raise ValueError(f"Invalid category target entry: {item!r}")
        parsed[key] = val
    if not parsed:
        raise ValueError("smoltalk category targets cannot be empty")
    return parsed


def _extract_qa_pair_with_reason(
    record: dict[str, Any],
    source_kind: str,
    max_prompt_chars: int = 380,
    max_response_chars: int = 1150,
    curate_smoltalk: bool = False,
    preserve_solitary_calc: bool = False,
) -> tuple[tuple[str, str, str] | None, str | None, str | None]:
    """Extract `(question_key, prompt, response)` along with `(reject_reason, category)`."""
    category_str: str | None = None
    if source_kind == "smoltalk":
        quality = record.get("quality")
        if quality is None or str(quality) not in {"good", "very_good"}:
            return None, "smoltalk_low_or_missing_quality", None
        category = record.get("category")
        category_str = "" if category is None else str(category)
        if curate_smoltalk:
            if category_str == "data-analysis":
                return None, "smoltalk_excluded_data_analysis", category_str
            if category_str not in _CURATED_SMOLTALK_CATEGORIES:
                return None, "smoltalk_other_category", category_str
        elif category_str not in _SFT_SMOLTALK_CATEGORIES:
            return None, "smoltalk_other_category", category_str

        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            return None, "smoltalk_malformed", category_str

        q_raw, a_raw = None, None
        for idx, msg in enumerate(messages[:-1]):
            if isinstance(msg, dict) and msg.get("role") == "user":
                nxt = messages[idx + 1]
                if isinstance(nxt, dict) and nxt.get("role") == "assistant":
                    q_raw, a_raw = msg.get("content"), nxt.get("content")
                    break
        if not isinstance(q_raw, str) or not isinstance(a_raw, str):
            return None, "smoltalk_malformed", category_str

        if curate_smoltalk:
            if _has_programming_code(q_raw) or _has_programming_code(a_raw):
                return None, "smoltalk_contains_code_block", category_str
            q = normalize_text(_strip_code_fences(q_raw), strip_boilerplate=True)
            a_norm = normalize_text(_strip_code_fences(a_raw), strip_boilerplate=True)
            if _is_meta_refusal(a_norm) or _is_meta_refusal(q):
                return None, "smoltalk_meta_refusal", category_str
            a = _strip_curated_preambles(a_norm)
            if _has_trailing_followup(a):
                return None, "smoltalk_trailing_followup", category_str
        else:
            q = normalize_text(_strip_code_fences(q_raw), strip_boilerplate=True)
            a = _strip_filler_prefix(
                normalize_text(_strip_code_fences(a_raw), strip_boilerplate=True)
            )
    elif source_kind in {"gsm8k", "math_drills"}:
        q_raw = record.get("question")
        a_raw = record.get("answer")
        if not isinstance(q_raw, str) or not isinstance(a_raw, str):
            return None, f"{source_kind}_malformed", None
        q = normalize_text(q_raw, strip_boilerplate=False)
        a = clean_gsm8k_answer(a_raw, preserve_solitary_calc=preserve_solitary_calc)
    else:
        raise ValueError(f"Unsupported SFT source_kind: {source_kind}")

    if len(q) < 10 or len(q) > max_prompt_chars or len(a) < 20 or len(a) > max_response_chars:
        return None, f"{source_kind}_length", category_str
    return (q, format_sft_prompt(q), f" {a}"), None, category_str


def extract_qa_pair(
    record: dict[str, Any],
    source_kind: str,
    max_prompt_chars: int = 380,
    max_response_chars: int = 1150,
    curate_smoltalk: bool = False,
    preserve_solitary_calc: bool = False,
) -> tuple[str, str, str] | None:
    """Extract and validate `(question_key, formatted_prompt, formatted_response)`."""
    pair, _, _ = _extract_qa_pair_with_reason(
        record,
        source_kind,
        max_prompt_chars=max_prompt_chars,
        max_response_chars=max_response_chars,
        curate_smoltalk=curate_smoltalk,
        preserve_solitary_calc=preserve_solitary_calc,
    )
    return pair


_BENCHMARK_EXCLUDED_LINEAR = frozenset({(2, 5, 15)})
_BENCHMARK_EXCLUDED_GCD = frozenset({(12, 18), (18, 12)})
_BENCHMARK_EXCLUDED_PCT = frozenset({(25, 80)})
_BENCHMARK_EXCLUDED_SPEED_TIME = frozenset({(60, 2.5)})
_WORD_AGENTS = ("Maya", "Devon", "Priya", "Liam", "Noah", "Elena", "Tara", "Omar")
_WORD_ITEMS = ("notebooks", "pencils", "stickers", "tickets", "books", "tiles", "folders")


def generate_math_drills(target: int, seed: int = 42) -> Iterator[dict[str, str]]:
    """Deterministically generate 1-2 step arithmetic and algebra drills disjoint from eval items."""
    if target <= 0:
        return
    rng = random.Random(seed + 101)
    max_candidates = target * 4 + 200
    for idx in range(max_candidates):
        family = idx % 6
        if family == 0:
            # Linear equation: ax + b = c or ax - b = c
            while True:
                a = rng.randint(2, 12)
                x = rng.randint(2, 25)
                b = rng.randint(1, 35)
                use_plus = rng.random() < 0.6
                c = (a * x + b) if use_plus else (a * x - b)
                if c > 0 and (not use_plus or (a, b, c) not in _BENCHMARK_EXCLUDED_LINEAR):
                    break
            ax_rhs = a * x
            if use_plus:
                eq = f"{a}x + {b} = {c}"
                step1 = f"Subtract {b} from both sides: {a}x = {c} - {b} = {ax_rhs}."
            else:
                eq = f"{a}x - {b} = {c}"
                step1 = f"Add {b} to both sides: {a}x = {c} + {b} = {ax_rhs}."
            templates = (
                f"Solve for x: {eq}.",
                f"Find the value of x that satisfies {eq}.",
                f"What is x if {eq}?",
            )
            q = rng.choice(templates)
            ans = f"{step1} Divide both sides by {a}: x = {ax_rhs} / {a} = {x}.\n#### {x}"
        elif family == 1:
            # Multi-step arithmetic and integer/decimal rate word problems
            if idx % 12 == 1:
                while True:
                    speed = rng.randrange(20, 96, 5)
                    time_h = rng.choice((1.5, 2.0, 2.5, 3.0, 3.5, 4.5))
                    if (speed, time_h) not in _BENCHMARK_EXCLUDED_SPEED_TIME and (speed * time_h).is_integer():
                        break
                dist = int(speed * time_h)
                vehicle = rng.choice(("train", "bus", "cyclist", "ferry", "runner"))
                q = f"A {vehicle} moves at {speed} km per hour for {time_h} hours. How far does it travel in km?"
                ans = (
                    f"Distance equals speed multiplied by time: "
                    f"{speed} * {time_h} = {dist} km.\n#### {dist}"
                )
            else:
                groups = rng.randint(3, 14)
                per_group = rng.randint(4, 15)
                extra = rng.randint(2, 18)
                total = groups * per_group
                name = rng.choice(_WORD_AGENTS)
                item = rng.choice(_WORD_ITEMS)
                if rng.random() < 0.5 and extra < total:
                    left = total - extra
                    q = (
                        f"{name} packs {groups} boxes with {per_group} {item} in each box, "
                        f"then hands out {extra} {item}. How many {item} remain?"
                    )
                    ans = (
                        f"First find the total packed: {groups} * {per_group} = {total} {item}. "
                        f"Subtract the {extra} handed out: {total} - {extra} = {left}.\n#### {left}"
                    )
                else:
                    combined = total + extra
                    q = (
                        f"{name} collects {groups} sets of {per_group} {item} and finds {extra} more. "
                        f"How many {item} does {name} have in total?"
                    )
                    ans = (
                        f"Multiply to count the sets: {groups} * {per_group} = {total} {item}. "
                        f"Add {extra} more: {total} + {extra} = {combined}.\n#### {combined}"
                    )
        elif family == 2:
            # Greatest common divisor (excluding (12, 18))
            while True:
                g = rng.randint(2, 16)
                m1 = rng.randint(2, 9)
                m2 = rng.randint(2, 9)
                if m1 != m2 and math.gcd(m1, m2) == 1:
                    n1, n2 = g * m1, g * m2
                    if (n1, n2) not in _BENCHMARK_EXCLUDED_GCD:
                        break
            f1 = [str(d) for d in range(1, n1 + 1) if n1 % d == 0]
            f2 = [str(d) for d in range(1, n2 + 1) if n2 % d == 0]
            q = rng.choice((
                f"What is the greatest common divisor of {n1} and {n2}?",
                f"Find the greatest common divisor (GCD) of {n1} and {n2}.",
            ))
            ans = (
                f"The factors of {n1} are {', '.join(f1)}. "
                f"The factors of {n2} are {', '.join(f2)}. "
                f"The largest shared factor is {g}.\n#### {g}"
            )
        elif family == 3:
            # Percentages (excluding 25% of 80)
            while True:
                pct = rng.choice((10, 15, 20, 25, 30, 40, 50, 60, 75))
                base = rng.randrange(20, 401, 20)
                if (pct, base) not in _BENCHMARK_EXCLUDED_PCT and (pct * base) % 100 == 0:
                    break
            val = (pct * base) // 100
            dec = f"{pct / 100:.2f}".rstrip("0").rstrip(".")
            q = f"Calculate {pct}% of {base}."
            ans = (
                f"Convert {pct}% to the decimal {dec}. "
                f"Multiply by {base}: {dec} * {base} = {val}.\n#### {val}"
            )
        elif family == 4:
            # Two-digit arithmetic and order of operations
            op = idx % 3
            if op == 0:
                a, b, c = rng.randint(12, 95), rng.randint(11, 89), rng.randint(5, 45)
                res = a + b - c
                q = f"Evaluate {a} + {b} - {c}."
                ans = f"First add {a} + {b} = {a + b}. Then subtract {c}: {a + b} - {c} = {res}.\n#### {res}"
            elif op == 1:
                a, b, c = rng.randint(2, 15), rng.randint(3, 18), rng.randint(4, 30)
                res = a * b + c
                q = f"Compute the value of {a} * {b} + {c}."
                ans = f"Multiply first: {a} * {b} = {a * b}. Then add {c}: {a * b} + {c} = {res}.\n#### {res}"
            else:
                div = rng.randint(3, 14)
                quot = rng.randint(4, 24)
                num = div * quot
                extra = rng.randint(3, 25)
                res = quot + extra
                q = f"Find ({num} / {div}) + {extra}."
                ans = f"Divide first: {num} / {div} = {quot}. Then add {extra}: {quot} + {extra} = {res}.\n#### {res}"
        else:
            # Geometry & unit conversion drills
            if idx % 2 == 0:
                w = rng.randint(4, 25)
                h = rng.randint(3, 20)
                if rng.random() < 0.5:
                    perim = 2 * (w + h)
                    q = f"Find the perimeter of a rectangle with length {w} cm and width {h} cm."
                    ans = f"Sum length and width: {w} + {h} = {w + h}. Multiply by 2: 2 * {w + h} = {perim} cm.\n#### {perim}"
                else:
                    area = w * h
                    q = f"What is the area of a rectangle with length {w} meters and width {h} meters?"
                    ans = f"Area equals length times width: {w} * {h} = {area} square meters.\n#### {area}"
            else:
                hours = rng.randint(2, 9)
                mins_extra = rng.randint(5, 45)
                total_mins = hours * 60 + mins_extra
                q = f"How many total minutes are in {hours} hours and {mins_extra} minutes?"
                ans = (
                    f"Multiply {hours} hours by 60 minutes per hour: {hours} * 60 = {hours * 60} minutes. "
                    f"Add {mins_extra} minutes: {hours * 60} + {mins_extra} = {total_mins}.\n#### {total_mins}"
                )
        yield {"question": q, "answer": ans}


def _stream_hf_records(
    dataset_name: str,
    config_name: str | None,
    split: str,
    shuffle_buffer_size: int = 0,
    seed: int = 42,
) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, name=config_name, split=split, streaming=True)
    rng = random.Random(seed) if shuffle_buffer_size > 0 else None
    buf: list[dict] = []
    try:
        for row in ds:
            item = dict(row)
            if rng is None:
                yield item
            elif len(buf) < shuffle_buffer_size:
                buf.append(item)
            else:
                idx = rng.randrange(shuffle_buffer_size)
                yield buf[idx]
                buf[idx] = item
        if rng is not None and buf:
            rng.shuffle(buf)
            yield from buf
    finally:
        buf.clear()
        del ds
        release_stream_memory()


def _rebalance_smoltalk_train_rows(
    train_entries: list[dict[str, Any]],
    max_smoltalk_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically cap `smoltalk` train rows via proportional category round-robin."""
    smoltalk_items = [
        (idx, entry)
        for idx, entry in enumerate(train_entries)
        if entry["row"]["source"] == "smoltalk"
    ]
    total_smoltalk_tokens = sum(int(entry["sup_tokens"]) for _, entry in smoltalk_items)
    if total_smoltalk_tokens <= max_smoltalk_tokens:
        return train_entries, {}

    queues: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
    for idx, entry in smoltalk_items:
        cat = str(entry.get("category") or entry["row"].get("category") or "uncategorized")
        queues[cat].append((idx, int(entry["sup_tokens"])))

    totals_by_cat = {cat: len(q) for cat, q in queues.items()}
    kept_by_cat = {cat: 0 for cat in queues}
    dropped_by_cat = {cat: 0 for cat in queues}
    kept_indices: set[int] = set()
    used_tokens = 0
    active = sorted(queues.keys())

    while active:
        best_cat = min(active, key=lambda c: (kept_by_cat[c] / totals_by_cat[c], c))
        idx, tok = queues[best_cat].popleft()
        if used_tokens + tok <= max_smoltalk_tokens:
            kept_indices.add(idx)
            used_tokens += tok
            kept_by_cat[best_cat] += 1
        else:
            dropped_by_cat[best_cat] += 1
        if not queues[best_cat]:
            active.remove(best_cat)

    rebalanced = [
        entry
        for idx, entry in enumerate(train_entries)
        if entry["row"]["source"] != "smoltalk" or idx in kept_indices
    ]
    return rebalanced, dropped_by_cat


def _compute_split_stats(entries: list[dict[str, Any]], has_encode_fn: bool) -> dict[str, Any]:
    """Compute per-split row counts, source shares, supervised token counts, and category counts."""
    rows = len(entries)
    rows_by_source: dict[str, int] = {}
    smoltalk_category_counts: dict[str, int] = {}
    sup_by_source: dict[str, int] = {}
    total_sup = 0

    for entry in entries:
        row = entry["row"]
        src = str(row["source"])
        rows_by_source[src] = rows_by_source.get(src, 0) + 1
        if src == "smoltalk":
            cat = entry.get("category") or row.get("category")
            if cat:
                cat_s = str(cat)
                smoltalk_category_counts[cat_s] = smoltalk_category_counts.get(cat_s, 0) + 1
        if has_encode_fn and entry["sup_tokens"] is not None:
            tok = int(entry["sup_tokens"])
            sup_by_source[src] = sup_by_source.get(src, 0) + tok
            total_sup += tok

    source_row_shares = (
        {src: round(cnt / rows, 6) for src, cnt in rows_by_source.items()} if rows > 0 else {}
    )
    if has_encode_fn:
        source_token_shares = (
            {src: round(cnt / total_sup, 6) for src, cnt in sup_by_source.items()}
            if total_sup > 0
            else {}
        )
    else:
        source_token_shares = None

    return {
        "rows": rows,
        "rows_by_source": rows_by_source,
        "source_row_shares": source_row_shares,
        "supervised_tokens": total_sup if has_encode_fn else None,
        "supervised_tokens_by_source": sup_by_source if has_encode_fn else None,
        "source_token_shares": source_token_shares,
        "smoltalk_category_counts": smoltalk_category_counts,
    }


def _write_jsonl_entries(path: Path, entries: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry["row"], ensure_ascii=False) + "\n")


def build_sft_corpus(
    output_dir: str | Path,
    manifest_path: str | Path,
    tokenizer_sha256: str,
    replay_jsonl: str | Path | None = None,
    smoltalk_target: int = 12_000,
    gsm8k_target: int = 7_000,
    replay_target: int = 1_200,
    seed: int = 42,
    val_fraction: float = 0.05,
    context_length: int = 512,
    encode_fn: Any | None = None,
    decontaminate_prompts: Iterable[str] = (),
    grounded_fraction: float = 0.20,
    custom_streams: Iterable[tuple[str, Iterable[dict[str, Any]], int]] | None = None,
    curate_smoltalk: bool = False,
    smoltalk_shuffle_buffer: int = 500,
    smoltalk_category_targets: dict[str, int] | str | None = None,
    smoltalk_max_scan: int | None = None,
    max_smoltalk_train_token_share: float | None = None,
    canonical_dedup: bool = False,
    question_only_decontam: bool = False,
    decontaminate_benchmark_json: str | Path | None = None,
    decontaminate_gsm8k_test: bool = False,
    decontaminate_sources: Iterable[tuple[str, Iterable[str]]] = (),
    preserve_solitary_calc: bool = False,
    math_drills_target: int = 0,
) -> dict[str, Any]:
    """Curate leak-free, token-budgeted educational Q&A pairs + complete-sentence STEM replay."""
    if max_smoltalk_train_token_share is not None:
        if not 0.0 <= max_smoltalk_train_token_share <= 1.0:
            raise ValueError(
                f"max_smoltalk_train_token_share must be in [0.0, 1.0], got {max_smoltalk_train_token_share}"
            )
        if encode_fn is None:
            raise ValueError("max_smoltalk_train_token_share requires encode_fn")

    category_targets = parse_smoltalk_category_targets(smoltalk_category_targets)
    allowed_smoltalk_cats = (
        _CURATED_SMOLTALK_CATEGORIES if curate_smoltalk else _SFT_SMOLTALK_CATEGORIES
    )
    if category_targets is not None:
        if curate_smoltalk and category_targets.get("data-analysis", 0) > 0:
            raise ValueError("data-analysis cannot have a positive target when curate_smoltalk=True")
        bad_cats = set(category_targets) - allowed_smoltalk_cats
        if bad_cats:
            raise ValueError(f"Unsupported smoltalk category targets: {sorted(bad_cats)}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "sft_train.jsonl"
    val_path = out / "sft_val.jsonl"

    prompt_dedup = ExactDeduplicator(normalize_whitespace=True)
    seen_canonical: dict[str, str] = {}
    duplicates_dropped_by_source: dict[str, int] = {}
    duplicate_samples: list[dict[str, str]] = []

    extra_decontam_sources = [(str(name), list(prompts)) for name, prompts in decontaminate_sources]
    use_question_only_decontam = (
        question_only_decontam
        or decontaminate_benchmark_json is not None
        or decontaminate_gsm8k_test
        or bool(extra_decontam_sources)
    )
    base_prompts = list(decontaminate_prompts)
    eval_ref: list[tuple[str, set[str]]] = []
    decontaminator: _QuestionDecontaminator | None = None
    if use_question_only_decontam:
        tagged_sources: list[tuple[str, Iterable[str]]] = []
        if base_prompts:
            tagged_sources.append(("sft_qa_prompts", base_prompts))
        if decontaminate_benchmark_json is not None:
            bench_qs = load_benchmark_qa_questions(decontaminate_benchmark_json)
            tagged_sources.append(("diagnostic_benchmark", bench_qs))
        if decontaminate_gsm8k_test:
            gsm_test_qs = load_gsm8k_test_questions()
            tagged_sources.append(("gsm8k_test", gsm_test_qs))
        tagged_sources.extend(extra_decontam_sources)
        decontaminator = _QuestionDecontaminator(tagged_sources)
    else:
        eval_ref = [
            (" ".join(_WORD_RE.findall(p.lower())), _normalized_words(p)) for p in base_prompts
        ]

    retriever: BM25PassageRetriever | None = None
    if replay_jsonl is not None and Path(replay_jsonl).is_file() and grounded_fraction > 0.0:
        retriever = BM25PassageRetriever.from_jsonl(replay_jsonl, max_docs=15_000)

    rejected: dict[str, int] = {}
    smoltalk_rejected_by_reason: dict[str, int] = {}
    counts: dict[str, int] = {}
    decontaminated_count = 0
    decontaminated_by_eval_source: dict[str, int] = {}
    decontaminated_by_train_source: dict[str, int] = {}
    decontamination_samples: list[dict[str, str]] = []
    overlong_skipped = 0
    rng = random.Random(seed)
    max_total_tokens = context_length + 1
    include_category_on_row = (
        curate_smoltalk
        or category_targets is not None
        or max_smoltalk_train_token_share is not None
    )

    if custom_streams is not None:
        streams = list(custom_streams)
    else:
        streams = [
            (
                "smoltalk",
                _stream_hf_records(
                    "HuggingFaceTB/smoltalk",
                    "smol-magpie-ultra",
                    "train",
                    shuffle_buffer_size=smoltalk_shuffle_buffer,
                    seed=seed,
                ),
                smoltalk_target,
            ),
            (
                "gsm8k",
                _stream_hf_records(
                    "openai/gsm8k", "main", "train", shuffle_buffer_size=0, seed=seed
                ),
                gsm8k_target,
            ),
        ]
    if math_drills_target > 0 and not any(k == "math_drills" for k, _, _ in streams):
        streams.append(
            (
                "math_drills",
                generate_math_drills(target=math_drills_target, seed=seed),
                math_drills_target,
            )
        )

    train_entries: list[dict[str, Any]] = []
    val_entries: list[dict[str, Any]] = []

    for kind, rows, target in streams:
        effective_target = target
        scan_limit = smoltalk_max_scan
        if kind == "smoltalk":
            if category_targets is not None:
                effective_target = min(target, sum(category_targets.values()))
            if scan_limit is None:
                scan_limit = (
                    target * 50
                    if (curate_smoltalk or category_targets is not None)
                    else target * 25
                )

        print(f"Streaming SFT source={kind} (target={effective_target})...", flush=True)
        kept = 0
        cat_kept: dict[str, int] = {}

        for raw_idx, rec in enumerate(rows):
            if kind == "smoltalk" and scan_limit is not None and raw_idx >= scan_limit:
                break
            extracted, reject_reason, category = _extract_qa_pair_with_reason(
                rec,
                kind,
                curate_smoltalk=curate_smoltalk,
                preserve_solitary_calc=preserve_solitary_calc,
            )
            if extracted is None:
                if kind == "smoltalk" and curate_smoltalk and reject_reason is not None:
                    rejected[reject_reason] = rejected.get(reject_reason, 0) + 1
                    smoltalk_rejected_by_reason[reject_reason] = (
                        smoltalk_rejected_by_reason.get(reject_reason, 0) + 1
                    )
                else:
                    rejected[kind] = rejected.get(kind, 0) + 1
                continue

            if kind == "smoltalk" and category_targets is not None:
                cat_key = category or ""
                if cat_kept.get(cat_key, 0) >= category_targets.get(cat_key, 0):
                    cap_reason = "smoltalk_category_cap_reached"
                    rejected[cap_reason] = rejected.get(cap_reason, 0) + 1
                    smoltalk_rejected_by_reason[cap_reason] = (
                        smoltalk_rejected_by_reason.get(cap_reason, 0) + 1
                    )
                    continue

            q_key, prompt, response = extracted

            if decontaminator is not None:
                hit = decontaminator.match(q_key)
                if hit is not None:
                    eval_source, matched_prompt, match_reason = hit
                    decontaminated_count += 1
                    decontaminated_by_eval_source[eval_source] = (
                        decontaminated_by_eval_source.get(eval_source, 0) + 1
                    )
                    decontaminated_by_train_source[kind] = (
                        decontaminated_by_train_source.get(kind, 0) + 1
                    )
                    if len(decontamination_samples) < 5:
                        decontamination_samples.append(
                            {
                                "train_source": kind,
                                "eval_source": eval_source,
                                "question": q_key,
                                "matched_eval_question": matched_prompt,
                                "match_reason": match_reason,
                            }
                        )
                    continue
            elif eval_ref and _is_decontaminated(q_key, eval_ref):
                decontaminated_count += 1
                decontaminated_by_eval_source["qualitative_prompts"] = (
                    decontaminated_by_eval_source.get("qualitative_prompts", 0) + 1
                )
                decontaminated_by_train_source[kind] = (
                    decontaminated_by_train_source.get(kind, 0) + 1
                )
                continue

            canon_q = canonicalize_question_key(q_key) or q_key
            if canonical_dedup:
                if canon_q in seen_canonical:
                    duplicates_dropped_by_source[kind] = (
                        duplicates_dropped_by_source.get(kind, 0) + 1
                    )
                    prompt_dedup.duplicates_dropped += 1
                    if len(duplicate_samples) < 5:
                        duplicate_samples.append(
                            {
                                "source": kind,
                                "retained_question": seen_canonical[canon_q],
                                "dropped_question": q_key,
                                "canonical_key": canon_q,
                            }
                        )
                    continue
            elif prompt_dedup.is_duplicate(q_key):
                duplicates_dropped_by_source[kind] = duplicates_dropped_by_source.get(kind, 0) + 1
                continue

            is_grounded = False
            if (
                kind == "smoltalk"
                and retriever is not None
                and rng.random() < grounded_fraction
            ):
                hits = retriever.query(q_key, top_k=1, min_matched_terms=3)
                if hits and hits[0].score >= 8.0:
                    candidate_prompt = format_sft_prompt(q_key, context=hits[0].text)
                    if encode_fn is None or (
                        len(encode_fn(candidate_prompt)) + len(encode_fn(response)) + 1
                        <= max_total_tokens
                    ):
                        prompt = candidate_prompt
                        is_grounded = True

            sup_tokens: int | None = None
            if encode_fn is not None:
                prompt_len = len(encode_fn(prompt))
                resp_len = len(encode_fn(response))
                if prompt_len + resp_len + 1 > max_total_tokens:
                    overlong_skipped += 1
                    continue
                sup_tokens = resp_len + (0 if prompt == "" else 1)

            if canonical_dedup:
                seen_canonical[canon_q] = q_key

            split_key = canon_q if canonical_dedup else q_key
            # Split strictly by normalized/canonical question key so variants never cross splits.
            split = assign_split(text_digest(split_key).hex(), seed=seed, val_fraction=val_fraction)
            row_dict: dict[str, Any] = {"prompt": prompt, "response": response, "source": kind}
            if kind == "smoltalk" and include_category_on_row and category:
                row_dict["category"] = category

            entry = {
                "row": row_dict,
                "sup_tokens": sup_tokens,
                "q_canon": canon_q,
                "category": category,
                "grounded": is_grounded,
            }
            if split == "val":
                val_entries.append(entry)
            else:
                train_entries.append(entry)
            kept += 1
            if category:
                cat_kept[category] = cat_kept.get(category, 0) + 1
            if kept >= effective_target:
                break
        counts[kind] = kept
        if kept < effective_target:
            print(
                f"WARNING: SFT source={kind} yielded {kept} < target={effective_target}",
                flush=True,
            )
        release_stream_memory()

    # Route Stage-1 train replay strictly to sft_train.jsonl (never into sft_val.jsonl).
    if replay_jsonl is not None and Path(replay_jsonl).is_file() and replay_target > 0:
        replay_kept = 0
        with Path(replay_jsonl).open("r", encoding="utf-8") as f_rep:
            for line in f_rep:
                if replay_kept >= replay_target:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                text = json.loads(stripped).get("text", "")
                snippet = snap_to_sentence_limit(
                    normalize_text(text, strip_boilerplate=True),
                    max_chars=900,
                )
                if len(snippet) < 120:
                    continue
                if prompt_dedup.is_duplicate(snippet):
                    duplicates_dropped_by_source["stem_replay"] = (
                        duplicates_dropped_by_source.get("stem_replay", 0) + 1
                    )
                    continue
                sup_tokens = None
                if encode_fn is not None:
                    resp_len = len(encode_fn(snippet))
                    if (resp_len + 1) > max_total_tokens:
                        overlong_skipped += 1
                        continue
                    sup_tokens = resp_len
                train_entries.append(
                    {
                        "row": {"prompt": "", "response": snippet, "source": "stem_replay"},
                        "sup_tokens": sup_tokens,
                        "q_canon": None,
                        "category": None,
                        "grounded": False,
                    }
                )
                replay_kept += 1
        counts["stem_replay"] = replay_kept

    rebalance_cap_dropped: dict[str, int] = {}
    if max_smoltalk_train_token_share is not None and max_smoltalk_train_token_share < 1.0:
        non_smoltalk_tokens = sum(
            int(e["sup_tokens"])
            for e in train_entries
            if e["row"]["source"] in {"gsm8k", "stem_replay", "math_drills"}
        )
        if non_smoltalk_tokens == 0:
            raise ValueError(
                "max_smoltalk_train_token_share < 1.0 requires non-zero gsm8k or stem_replay train tokens"
            )
        max_smoltalk_tokens = math.floor(
            (max_smoltalk_train_token_share / (1.0 - max_smoltalk_train_token_share))
            * non_smoltalk_tokens
        )
        train_entries, rebalance_cap_dropped = _rebalance_smoltalk_train_rows(
            train_entries, max_smoltalk_tokens
        )

    _write_jsonl_entries(train_path, train_entries)
    _write_jsonl_entries(val_path, val_entries)

    train_n = len(train_entries)
    val_n = len(val_entries)
    all_entries = train_entries + val_entries
    grounded_count = sum(1 for e in all_entries if e["grounded"])
    for src in ("smoltalk", "gsm8k", "math_drills", "stem_replay"):
        if src in counts or any(e["row"]["source"] == src for e in all_entries):
            counts[src] = sum(1 for e in all_entries if e["row"]["source"] == src)

    train_q_canons = {e["q_canon"] for e in train_entries if e["q_canon"] is not None}
    val_q_canons = {e["q_canon"] for e in val_entries if e["q_canon"] is not None}
    train_val_canonical_overlap = len(train_q_canons & val_q_canons)

    has_encode_fn = encode_fn is not None
    train_stats = _compute_split_stats(train_entries, has_encode_fn)
    val_stats = _compute_split_stats(val_entries, has_encode_fn)

    print(
        f"SFT build complete: train={train_n}, val={val_n}, counts={counts}, "
        f"grounded={grounded_count}, overlong_skipped={overlong_skipped}, "
        f"decontaminated={decontaminated_count}",
        flush=True,
    )
    sources_meta = [
        SourceSpec(
            dataset_name="HuggingFaceTB/smoltalk",
            config_name="smol-magpie-ultra",
            split="train",
            max_kept_records=counts.get("smoltalk", 0),
            license_name="Apache-2.0",
            terms_note="Strict good/very_good educational STEM/reasoning/math <=512 tokens",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/smoltalk",
        ).to_metadata(),
        SourceSpec(
            dataset_name="openai/gsm8k",
            config_name="main",
            split="train",
            max_kept_records=counts.get("gsm8k", 0),
            license_name="MIT",
            terms_note="Grade-school math word problems with normalized step-by-step solutions",
            dataset_url="https://huggingface.co/datasets/openai/gsm8k",
        ).to_metadata(),
        SourceSpec(
            dataset_name="local:stem_v3_main_replay",
            config_name="train_only",
            split="train",
            max_kept_records=counts.get("stem_replay", 0),
            license_name="Apache-2.0 / ODC-By-1.0",
            terms_note="Sentence-aligned Stage-1 STEM replay routed strictly to sft_train.jsonl",
            dataset_url="https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
        ).to_metadata(),
    ]
    if counts.get("math_drills", 0) > 0:
        sources_meta.append(
            SourceSpec(
                dataset_name="local:synthetic_math_drills",
                config_name="arithmetic_algebra_v1",
                split="train_val",
                max_kept_records=counts["math_drills"],
                license_name="MIT",
                terms_note="Disjoint 1-2 step arithmetic, rate, GCD, percent, and linear algebra drills",
                dataset_url="https://github.com/sahil-gaund03/nexus-llm",
            ).to_metadata()
        )
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "val_fraction": val_fraction,
        "context_length": context_length,
        "prompt_template": "Question: {question}\\nAnswer:",
        "sources": sources_meta,
        "counts": counts,
        "grounded_examples": grounded_count,
        "rejected": rejected,
        "overlong_skipped": overlong_skipped,
        "decontaminated_dropped": decontaminated_count,
        "duplicates_dropped": prompt_dedup.duplicates_dropped,
        "curation": {
            "curate_smoltalk": curate_smoltalk,
            "smoltalk_shuffle_buffer": smoltalk_shuffle_buffer,
            "smoltalk_category_targets": category_targets,
            "max_smoltalk_train_token_share": max_smoltalk_train_token_share,
            "canonical_dedup": canonical_dedup,
            "question_only_decontam": use_question_only_decontam,
            "preserve_solitary_calc": preserve_solitary_calc,
            "math_drills_target": math_drills_target,
            "smoltalk_rejected_by_reason": smoltalk_rejected_by_reason,
            "rebalance_cap_dropped": rebalance_cap_dropped,
            "duplicates_dropped_by_source": duplicates_dropped_by_source,
            "duplicate_samples": duplicate_samples,
            "decontaminated_by_eval_source": decontaminated_by_eval_source,
            "decontaminated_by_train_source": decontaminated_by_train_source,
            "decontamination_samples": decontamination_samples,
            "train_val_canonical_overlap": train_val_canonical_overlap,
            "train_stats": train_stats,
            "val_stats": val_stats,
        },
        "tokenizer": {
            "tokenizer_sha256": tokenizer_sha256,
            "corpus_manifest_hash": sha256_file(train_path),
        },
        "sft_files": {
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
            "train_examples": train_n,
            "val_examples": val_n,
        },
    }
    mpath = Path(manifest_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def encode_with_tokenizer_json(tokenizer_json: str | Path) -> Any:
    """Return a fast encode(text) -> list[int] callable from `tokenizer.json`."""
    tok = load_tokenizer(tokenizer_json)
    return lambda text: tok.encode(text).ids


class SFTDataset(Dataset):
    """Fixed-length padded SFT examples with prompt and pad targets masked to -100."""

    def __init__(
        self,
        jsonl_path: str | Path,
        encode_fn: Any,
        context_length: int,
        eos_token_id: int,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        drop_truncated: bool = True,
    ) -> None:
        self.context_length = context_length
        self.ignore_index = ignore_index
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.sources: list[str] = []
        self.dropped_overlong = 0
        self.skipped_short = 0

        span = context_length + 1
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                prompt_ids = list(encode_fn(row.get("prompt", "")))
                resp_ids = list(encode_fn(row["response"])) + [eos_token_id]

                if len(prompt_ids) + len(resp_ids) > span:
                    if drop_truncated:
                        self.dropped_overlong += 1
                        continue
                    reserve_resp = min(16, max(2, span // 2))
                    max_prompt = max(0, span - reserve_resp)
                    if len(prompt_ids) > max_prompt:
                        prompt_ids = prompt_ids[:max_prompt]

                full = (prompt_ids + resp_ids)[:span]
                valid_len = len(full)
                if valid_len <= len(prompt_ids) + 1:
                    self.skipped_short += 1
                    continue

                padded = full + [pad_token_id] * (span - valid_len)
                seq = torch.tensor(padded, dtype=torch.long)
                input_ids = seq[:-1]
                targets = seq[1:].clone()

                if len(prompt_ids) > 1:
                    targets[: len(prompt_ids) - 1] = ignore_index
                if valid_len - 1 < context_length:
                    targets[valid_len - 1 :] = ignore_index

                self.samples.append((input_ids, targets))
                self.sources.append(str(row.get("source", "unknown")))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]
