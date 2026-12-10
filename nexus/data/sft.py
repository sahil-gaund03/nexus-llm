"""Educational Q&A Supervised Fine-Tuning (SFT) curation and loss-masked dataset."""

import json
import random
import re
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
_FILLER_PREFIX_RE = re.compile(
    r"^(?:sure|certainly|of course|great question|absolutely)[!,.: ]+",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_SFT_SMOLTALK_CATEGORIES = frozenset({"information-seeking", "reasoning", "math", "data-analysis"})


def format_sft_prompt(question: str, context: str | None = None) -> str:
    """Build a seam-invariant SFT prompt matching ByteLevel(add_prefix_space=False)."""
    q_clean = question.strip()
    if context is not None and context.strip():
        return f"Context: {context.strip()}\nQuestion: {q_clean}\nAnswer:"
    return f"Question: {q_clean}\nAnswer:"


def clean_gsm8k_answer(text: str) -> str:
    """Strip GSM8K calculator tags (`<<...>>`) and normalize final answer marker."""
    cleaned = _CALC_TAG_RE.sub("", text)
    cleaned = _GSM8K_FINAL_RE.sub(r"\n\nFinal Answer: \1", cleaned)
    return normalize_text(cleaned, strip_boilerplate=False)


def _strip_code_fences(text: str) -> str:
    stripped = _CODE_FENCE_OPEN_RE.sub("", text).replace("```", "")
    return stripped


def _strip_filler_prefix(text: str) -> str:
    cleaned = _FILLER_PREFIX_RE.sub("", text).strip()
    return cleaned[0].upper() + cleaned[1:] if len(cleaned) > 1 else cleaned


def _normalized_words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _is_decontaminated(
    question: str,
    eval_prompts: list[tuple[str, set[str]]],
    jaccard_threshold: float = 0.70,
) -> bool:
    """Return True if `question` stays clear of held-out eval prompts."""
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


def extract_qa_pair(
    record: dict[str, Any],
    source_kind: str,
    max_prompt_chars: int = 380,
    max_response_chars: int = 1150,
) -> tuple[str, str, str] | None:
    """Extract and validate `(question_key, formatted_prompt, formatted_response)`."""
    if source_kind == "smoltalk":
        quality = record.get("quality")
        if quality is None or str(quality) not in {"good", "very_good"}:
            return None
        category = record.get("category")
        if category is None or str(category) not in _SFT_SMOLTALK_CATEGORIES:
            return None

        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            return None

        q_raw, a_raw = None, None
        for idx, msg in enumerate(messages[:-1]):
            if isinstance(msg, dict) and msg.get("role") == "user":
                nxt = messages[idx + 1]
                if isinstance(nxt, dict) and nxt.get("role") == "assistant":
                    q_raw, a_raw = msg.get("content"), nxt.get("content")
                    break
        if not isinstance(q_raw, str) or not isinstance(a_raw, str):
            return None

        q = normalize_text(_strip_code_fences(q_raw), strip_boilerplate=True)
        a = _strip_filler_prefix(normalize_text(_strip_code_fences(a_raw), strip_boilerplate=True))
    elif source_kind == "gsm8k":
        q_raw = record.get("question")
        a_raw = record.get("answer")
        if not isinstance(q_raw, str) or not isinstance(a_raw, str):
            return None
        q = normalize_text(q_raw, strip_boilerplate=False)
        a = clean_gsm8k_answer(a_raw)
    else:
        raise ValueError(f"Unsupported SFT source_kind: {source_kind}")

    if len(q) < 10 or len(q) > max_prompt_chars:
        return None
    if len(a) < 20 or len(a) > max_response_chars:
        return None
    return q, format_sft_prompt(q), f" {a}"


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
) -> dict[str, Any]:
    """Curate leak-free, token-budgeted educational Q&A pairs + complete-sentence STEM replay."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "sft_train.jsonl"
    val_path = out / "sft_val.jsonl"

    prompt_dedup = ExactDeduplicator(normalize_whitespace=True)
    eval_ref = [
        (" ".join(_WORD_RE.findall(p.lower())), _normalized_words(p)) for p in decontaminate_prompts
    ]
    retriever: BM25PassageRetriever | None = None
    if replay_jsonl is not None and Path(replay_jsonl).is_file() and grounded_fraction > 0.0:
        retriever = BM25PassageRetriever.from_jsonl(replay_jsonl, max_docs=15_000)

    rejected: dict[str, int] = {}
    counts: dict[str, int] = {}
    grounded_count = 0
    decontaminated_count = 0
    overlong_skipped = 0
    train_n = 0
    val_n = 0
    rng = random.Random(seed)
    max_total_tokens = context_length + 1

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
                    shuffle_buffer_size=500,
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

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
    ):
        for kind, rows, target in streams:
            print(f"Streaming SFT source={kind} (target={target})...", flush=True)
            kept = 0
            for raw_idx, rec in enumerate(rows):
                if kind == "smoltalk" and raw_idx >= target * 25:
                    break
                extracted = extract_qa_pair(rec, kind)
                if extracted is None:
                    rejected[kind] = rejected.get(kind, 0) + 1
                    continue
                q_key, prompt, response = extracted

                if eval_ref and _is_decontaminated(q_key, eval_ref):
                    decontaminated_count += 1
                    continue
                if prompt_dedup.is_duplicate(q_key):
                    continue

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
                            grounded_count += 1

                if encode_fn is not None:
                    tok_total = len(encode_fn(prompt)) + len(encode_fn(response)) + 1
                    if tok_total > max_total_tokens:
                        overlong_skipped += 1
                        continue

                # Split strictly by normalized question key so identical prompts never cross splits.
                split = assign_split(text_digest(q_key).hex(), seed=seed, val_fraction=val_fraction)
                line = (
                    json.dumps(
                        {"prompt": prompt, "response": response, "source": kind},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if split == "val":
                    f_val.write(line)
                    val_n += 1
                else:
                    f_train.write(line)
                    train_n += 1
                kept += 1
                if kept >= target:
                    break
            counts[kind] = kept
            if kept < target:
                print(
                    f"WARNING: SFT source={kind} yielded {kept} < target={target}",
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
                    if len(snippet) < 120 or prompt_dedup.is_duplicate(snippet):
                        continue
                    if encode_fn is not None and (len(encode_fn(snippet)) + 1) > max_total_tokens:
                        overlong_skipped += 1
                        continue
                    out_line = (
                        json.dumps(
                            {"prompt": "", "response": snippet, "source": "stem_replay"},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f_train.write(out_line)
                    train_n += 1
                    replay_kept += 1
            counts["stem_replay"] = replay_kept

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
