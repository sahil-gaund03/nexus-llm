"""Educational Q&A Supervised Fine-Tuning (SFT) curation and loss-masked dataset."""

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from nexus.data.clean import normalize_text
from nexus.data.deduplicate import ExactDeduplicator, text_digest
from nexus.data.shard import assign_split
from nexus.data.source import SourceSpec, release_stream_memory
from tokenizer.train_tokenizer import sha256_file

_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_GSM8K_FINAL_RE = re.compile(r"\n*####\s*(.+)$")
_SFT_SMOLTALK_CATEGORIES = frozenset({"information-seeking", "reasoning", "math", "data-analysis"})


@dataclass(frozen=True)
class SFTBuildResult:
    """Summary metrics for prepared Stage-2 SFT train/val JSONL datasets."""

    train_examples: int
    val_examples: int
    duplicates_dropped: int
    rejected: dict[str, int]
    train_path: str
    val_path: str


def clean_gsm8k_answer(text: str) -> str:
    """Strip GSM8K calculator tags (`<<...>>`) and normalize final answer marker."""
    cleaned = _CALC_TAG_RE.sub("", text)
    cleaned = _GSM8K_FINAL_RE.sub(r"\n\nFinal Answer: \1", cleaned)
    return normalize_text(cleaned, strip_boilerplate=False)


def extract_qa_pair(
    record: dict[str, Any],
    source_kind: str,
    max_prompt_chars: int = 400,
    max_response_chars: int = 1400,
) -> tuple[str, str] | None:
    """Extract and validate `(prompt, response)` for concise educational Q&A SFT."""
    if source_kind == "smoltalk":
        quality = record.get("quality")
        if quality is not None and str(quality) not in {"good", "very_good"}:
            return None
        category = record.get("category")
        if category is not None and str(category) not in _SFT_SMOLTALK_CATEGORIES:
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

        q = normalize_text(q_raw, strip_boilerplate=True)
        a = normalize_text(a_raw, strip_boilerplate=True)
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
    if len(a) < 25 or len(a) > max_response_chars:
        return None
    if "```" in q or "```" in a:
        return None
    return f"{q}\n\n", a


def _stream_hf_records(dataset_name: str, config_name: str | None, split: str) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, name=config_name, split=split, streaming=True)
    try:
        for row in ds:
            yield dict(row)
    finally:
        del ds
        release_stream_memory()


def build_sft_corpus(
    output_dir: str | Path,
    manifest_path: str | Path,
    tokenizer_sha256: str,
    replay_jsonl: str | Path | None = None,
    smoltalk_target: int = 12_000,
    gsm8k_target: int = 7_500,
    replay_target: int = 3_500,
    seed: int = 42,
    val_fraction: float = 0.05,
    custom_streams: Iterable[tuple[str, Iterable[dict[str, Any]], int]] | None = None,
) -> dict[str, Any]:
    """Curate, deduplicate, and split permissive educational Q&A pairs + STEM replay."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "sft_train.jsonl"
    val_path = out / "sft_val.jsonl"

    dedup = ExactDeduplicator(normalize_whitespace=True)
    rejected: dict[str, int] = {}
    counts: dict[str, int] = {}
    train_n = 0
    val_n = 0

    if custom_streams is not None:
        streams = list(custom_streams)
    else:
        streams = [
            (
                "smoltalk",
                _stream_hf_records("HuggingFaceTB/smoltalk", "smol-magpie-ultra", "train"),
                smoltalk_target,
            ),
            ("gsm8k", _stream_hf_records("openai/gsm8k", "main", "train"), gsm8k_target),
        ]

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
    ):
        for kind, rows, target in streams:
            print(f"Streaming SFT source={kind} (target={target})...", flush=True)
            kept = 0
            for raw_idx, rec in enumerate(rows):
                if kind == "smoltalk" and raw_idx >= target * 12:
                    break
                pair = extract_qa_pair(rec, kind)
                if pair is None:
                    rejected[kind] = rejected.get(kind, 0) + 1
                    continue
                prompt, response = pair
                joined = f"{prompt}{response}"
                if dedup.is_duplicate(joined):
                    continue
                digest_hex = text_digest(joined).hex()
                split = assign_split(digest_hex, seed=seed, val_fraction=val_fraction)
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
            release_stream_memory()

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
                    snippet = normalize_text(text[:1600], strip_boilerplate=True)
                    if len(snippet) < 100 or dedup.is_duplicate(snippet):
                        continue
                    digest_hex = text_digest(snippet).hex()
                    split = assign_split(digest_hex, seed=seed, val_fraction=val_fraction)
                    out_line = (
                        json.dumps(
                            {"prompt": "", "response": snippet, "source": "stem_replay"},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    if split == "val":
                        f_val.write(out_line)
                        val_n += 1
                    else:
                        f_train.write(out_line)
                        train_n += 1
                    replay_kept += 1
            counts["stem_replay"] = replay_kept

    print(
        f"SFT build complete: train={train_n}, val={val_n}, counts={counts}",
        flush=True,
    )
    sources_meta = [
        SourceSpec(
            dataset_name="HuggingFaceTB/smoltalk",
            config_name="smol-magpie-ultra",
            split="train",
            max_kept_records=counts.get("smoltalk", 0),
            license_name="Apache-2.0",
            terms_note="Filtered to educational STEM/reasoning/math categories <=1800 chars",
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
    ]
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "val_fraction": val_fraction,
        "sources": sources_meta,
        "counts": counts,
        "rejected": rejected,
        "duplicates_dropped": dedup.duplicates_dropped,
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
    ) -> None:
        self.context_length = context_length
        self.ignore_index = ignore_index
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []

        span = context_length + 1
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                prompt_ids = list(encode_fn(row.get("prompt", "")))
                resp_ids = list(encode_fn(row["response"])) + [eos_token_id]

                # Reserve room for response tokens (up to 16 tokens on normal contexts).
                reserve_resp = min(16, max(2, span // 2))
                max_prompt = max(0, span - reserve_resp)
                if len(prompt_ids) > max_prompt:
                    prompt_ids = prompt_ids[:max_prompt]

                full = (prompt_ids + resp_ids)[:span]
                valid_len = len(full)
                if valid_len <= len(prompt_ids) + 1:
                    continue

                padded = full + [pad_token_id] * (span - valid_len)
                seq = torch.tensor(padded, dtype=torch.long)
                input_ids = seq[:-1]
                targets = seq[1:].clone()

                # First supervised target is targets[len(prompt_ids) - 1] == resp_ids[0].
                if len(prompt_ids) > 1:
                    targets[: len(prompt_ids) - 1] = ignore_index
                # Mask pad predictions after the final valid target at index valid_len - 2.
                if valid_len - 1 < context_length:
                    targets[valid_len - 1 :] = ignore_index

                self.samples.append((input_ids, targets))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]
