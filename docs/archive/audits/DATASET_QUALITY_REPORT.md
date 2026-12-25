# NEXUS-LLM Stage-2.1 Diagnostic Audit — Dataset Quality & Tokenizer Report (Areas 1 & 3)

**Audit Scope:** Area 1 (Data: SFT dataset composition, filtering, formatting, deduplication, and train/val/eval leakage) & Area 3 (Tokenizer: loading, special tokens, encoding/decoding, `\n\n` concatenation seam, and numeric/subword fragmentation).  
**Audited Baseline:** Stage-2 Educational Q&A SFT (`nexus-20m-stem-sft`, Colab git commit `8979781`, `17,465,088` parameters, `2,000` steps, `last_train_loss=1.6267`, `best_val_loss=1.8064`, `perplexity=6.0884`, `21,400` train / `1,127` val examples, `242,689` val tokens).  
**Constraint Compliance:** Strictly read-only inspection and in-memory tokenizer probing. Zero edits to source code, tests, configs, notebooks, checkpoints, tokenizer artifacts, or datasets; zero training or dataset builds started.

---

## 1. Executive Summary

Direct inspection of `nexus/data/sft.py`, `nexus/data/deduplicate.py`, `nexus/data/clean.py`, `nexus/data/shard.py`, `tokenizer/train_tokenizer.py`, `notebooks/nexus_colab_training.ipynb`, and the verbatim Stage-2 Colab logs identifies **seven concrete data and tokenizer defects** contributing directly to semantic repetition, topic drift, math errors, and weak instruction following despite monotonically falling validation loss (`1.9649 → 1.8064`):

1. **Stage-1 `train.jsonl` → Stage-2 `sft_val.jsonl` Leakage (`Critical`):** `notebooks/nexus_colab_training.ipynb:516` passes Stage-1 `train.jsonl` (already trained for `~5.45` epochs in `nexus_20m_stem_main_report.json`) as `--replay-jsonl`, and `nexus/data/sft.py:194-208` routes `~5%` (`~175` docs, `~100%` supervised tokens) directly into `sft_val.jsonl`. Stage-2 `val_loss` (`1.8064`) is therefore evaluated partly on memorized Stage-1 training documents.
2. **`stem_replay` Mid-Sentence Slicing, Arbitrary `<|eos|>` Supervision & Essay-Gradient Dilution (`High`):** `sft.py:191,198` slices raw Stage-1 text at `text[:1600]` mid-word/mid-sentence with `prompt=""`, causing `SFTDataset` to supervise `~100%` of tokens (up to `512`/example vs much shorter Q&A answers) and place `<|eos|>` at arbitrary cutoffs—amplifying unprompted essay continuation and corrupting stop-token calibration, while omitting `stem_replay` from `manifest["sources"]` (`sft.py:216-240`).
3. **Lack of Chat/Role Tokens, Unused `<|bos|>`, and Verified `\n\n` Tokenizer Seam Mismatch (`High`):** Stage-2 reuses the Stage-1 `8,000`-vocab `ByteLevel` BPE (`add_prefix_space=False`, `tokenizer_sha256=ae748482...`) with zero role markers (`sft.py:91`) and encodes `prompt` (`"...?\n\n"`) and `response` separately (`sft.py:284-285`). An in-memory `tokenizers` probe proves `tok.encode(prompt).ids + tok.encode(response).ids != tok.encode(prompt + response).ids` at the `\n\n` boundary (`'ĊĊ'` single pre-token vs `'Ċ'`, `'Ċ'` split before non-space text), while `cmd_evaluate` (`scripts/run_training.py:198`) omits `\n\n` entirely.
4. **`smoltalk` Sequential Unshuffled Prefix, Permissive `None` Metadata Pass-Through, Code Exclusion & Register Mismatch (`High`):** `smoltalk` (`12,000` rows, `53.27%`) is streamed sequentially without shuffling (`raw_idx < 144,000`, `sft.py:150`), accepts `quality is None` / `category is None` (`sft.py:52-57`), keeps only the first turn (`sft.py:64-69`), drops all ` ``` ` code-fenced CS answers (`sft.py:89`), and exhibits college-level verbose Magpie prompts (calculus, survey CI, conditional probability in Colab Sample docs 0–2) mismatched to the elementary 16-prompt eval suite and `17.47M` model capacity.
5. **Weak Exact-Only Deduplication & Zero Eval/Stage-1-Val Contamination Guard (`Medium`):** `ExactDeduplicator` (`deduplicate.py:10-30`) hashes only whitespace-collapsed `f"{prompt}{response}"`, allowing identical `prompt` with distinct `response` and near-duplicates across splits, with zero overlap check against `QUALITATIVE_PROMPTS` (`scripts/run_training.py:20-39`) or Stage-1 `val.jsonl`.
6. **`gsm8k` Stream Exhaustion Shortfall (`7,027` vs `7,500`) (`Medium`):** `openai/gsm8k` (`train` = `7,473` raw rows) yields `7,027` kept rows (`31.19%`), `473` short of `target=7,500`, due to `extract_qa_pair` length/code filters and deduplication.
7. **`8k` ByteLevel BPE Subword & Multi-Digit Arithmetic Fragmentation (`Medium`):** Without digit-grouping pre-tokenization or domain-adapted SFT tokens, multi-digit GSM8K integers and STEM terms fragment inconsistently inside a `512`-token window, increasing `span=513` truncation risk.

---

## 2. Artifact Availability & Epistemic Boundary

Local workspace verification (`Path('.').rglob(...)` across `D:\NEXUS-LLM`) confirms that **no Stage-1 or Stage-2 datasets, manifests, tokenizer files, or `.pt` checkpoints exist locally** outside transient pytest caches (`.pytest_cache/tmp/...`). All Stage-2 build/training artifacts reside on Google Drive (`/content/drive/MyDrive/nexus-llm-runs/`).

| Artifact | Local Status in `D:\NEXUS-LLM` | Ground-Truth Source Used in This Audit |
| :--- | :--- | :--- |
| Pipeline & tokenizer code, configs, notebook, tests | **Present locally** | Direct inspection of `nexus/data/*.py`, `tokenizer/train_tokenizer.py`, `scripts/*.py`, `notebooks/nexus_colab_training.ipynb`, `tests/*.py` |
| Stage-1 `nexus-20m-stem-main` report | **Present locally** | `experiments/logs/nexus_20m_stem_main_report.json` (`52,012` train docs, `54,104,334` train tokens, `294,912,000` tokens seen, `tokenizer_sha256=ae748482...`) |
| Stage-2 Colab build, training & eval logs | **Quoted verbatim in `ORIGINAL_REQUEST.md`** | Exact counts (`train=21400`, `val=1127`, `counts={'smoltalk': 12000, 'gsm8k': 7027, 'stem_replay': 3500}`), Sample docs 0–2, `num_tokens=242689`, `tokenizer_sha256=ae748482...` |
| `stem_v3_sft_data/sft_train.jsonl`, `sft_val.jsonl`, `stem_v3_sft_manifest.json` | **Absent locally** (Drive-only) | Code-verified mechanisms + **read-only Colab probes** (§5) required for exact per-source rejection, length, and overlap counts |
| `stem_v3_main_tokenizer/tokenizer.json` & `tokenizer_config.json` | **Absent locally** (Drive-only) | `train_tokenizer.py` behavior verified via in-memory `tokenizers` probe; exact 8k merge table & SFT token lengths require Drive `tokenizer.json` (§5) |
| `stem_v3_main_data/splits/{train,val}.jsonl` | **Absent locally** (Drive-only) | Provenance traced via `notebooks/nexus_colab_training.ipynb:516` and `nexus_20m_stem_main_report.json` |

Every problem in §4 strictly separates **(A) Code-/Log-Verified Facts** from **(B) Drive-Artifact-Gated Uncertainties**, pairing each uncertainty with a concrete read-only probe in §5.

---

## 3. Quantitative SFT Corpus Accounting

From verbatim Colab output (`ORIGINAL_REQUEST.md:47-50`) and `nexus/data/sft.py:106-258`:

| Source | `target` (`prepare_sft.py`) | Kept Examples | Share of `22,527` | Formatting in JSONL (`sft.py`) | Expected `val` Rows (`val_fraction=0.05`) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`) | `12,000` | `12,000` | **53.27%** (`53.2694%`) | `prompt=f"{q}\n\n"`, `response=a` | `~600` (exact count Drive-gated) |
| `openai/gsm8k` (`main`, `train`) | `7,500` | `7,027` | **31.19%** (`31.1937%`) | `prompt=f"{q}\n\n"`, `response=clean_gsm8k_answer(a)` | `~351` (exact count Drive-gated) |
| `stem_replay` (`stem_v3_main_data/splits/train.jsonl`) | `3,500` | `3,500` | **15.54%** (`15.5369%`) | `prompt=""`, `response=normalize_text(text[:1600])` | **`~175`** (`0.05 × 3500`) |
| **Total** | **`23,000`** | **`22,527`** | **100.00%** | `sft_train=21,400` (`94.997%`), `sft_val=1,127` (`5.003%`) | **`1,127` observed** (`242,689` val tokens = `215.34` supervised tok/ex) |

---

## 4. Detailed Findings (Areas 1 & 3)

### Problem 1 (Area 1): Stage-1 `train.jsonl` → Stage-2 `sft_val.jsonl` Validation Leakage

- **Evidence:**
  - *(Code-verified)* `notebooks/nexus_colab_training.ipynb:516` defines `REPLAY_JSONL = RUNS_ROOT / "stem_v3_main_data" / "splits" / "train.jsonl"` and lines `594-595` pass `--replay-jsonl` into `scripts/prepare_sft.py`.
  - *(Code-verified)* `nexus/data/sft.py:194-208` computes `split = assign_split(digest_hex, seed=seed, val_fraction=val_fraction)` on every `stem_replay` snippet (`val_fraction=0.05`, `seed=42`) and writes `split == "val"` rows to `sft_val.jsonl`.
  - *(Log-verified)* `experiments/logs/nexus_20m_stem_main_report.json:12,21-22` shows `stem_v3_main_data/splits/train.jsonl` (`52,012` docs, `54,104,334` tokens) was already trained on for `294,912,000 / 54,104,334 ≈ 5.45` epochs during Stage-1 (`nexus-20m-stem-main`).
  - *(Arithmetic + Log-verified)* At `3,500` `stem_replay` examples and `val_fraction=0.05`, `~175` Stage-1 training snippets (`~15.5%` of `1,127` `sft_val` examples) leak into `sft_val.jsonl`. Because `prompt=""`, `SFTDataset` (`sft.py:304-308`) leaves `targets[0 .. valid_len-2]` unmasked (`~100%` supervised tokens), so those `~175` leaked examples represent a disproportionately large share of the `242,689` validation tokens (`ORIGINAL_REQUEST.md:48`).
  - *(Drive-gated uncertainty)* Exact count of `stem_replay` rows in `sft_val.jsonl`, their exact token count within `242,689`, and per-source `val_loss` (`smoltalk` vs `gsm8k` vs `stem_replay`) require inspecting `sft_val.jsonl` and `best_val.pt` on Drive (§5 Probes A1, A5).
- **Root cause or uncertainty:** `build_sft_corpus` (`sft.py:181-210`) treats `replay_jsonl` identically to unsplit external streams (`assign_split`), failing to bind Stage-1 `train.jsonl` strictly to `sft_train.jsonl` (and optionally Stage-1 `val.jsonl` to `sft_val.jsonl`, or keeping `sft_val.jsonl` pure Q&A).
- **Severity:** **Critical**
- **Recommended fix:** Route Stage-1 `train.jsonl` replay strictly into `sft_train.jsonl` only (never `sft_val.jsonl`). Either evaluate Stage-1 retention separately on Stage-1 `stem_v3_main` `val.jsonl` shards (zero overlap with Stage-1 `train`), or if replay validation is kept, draw `sft_val` replay strictly from Stage-1 `val.jsonl` while keeping Q&A `val_loss` reported separately per source.
- **Expected impact:** Eliminates `~175` memorized Stage-1 training docs from `sft_val.jsonl`, removing artificial downward bias on SFT `val_loss` and making `val_loss` an honest signal of Q&A generalization.
- **Verification test:** Assert in `tests/test_sft_pipeline.py` that `0` records with `"source": "stem_replay"` from `--replay-jsonl` appear in `sft_val.jsonl` (and `find_leakage(stage1_train_texts, sft_val_texts) == 0`).

---

### Problem 2 (Area 1): `stem_replay` Mid-Sentence `text[:1600]` Slicing, Arbitrary `<|eos|>` Targets, Token-Level Gradient Dilution & Manifest Omission

- **Evidence:**
  - *(Code-verified)* `nexus/data/sft.py:191`: `snippet = normalize_text(text[:1600], strip_boilerplate=True)` hard-truncates Stage-1 documents at character `1600` without sentence- or paragraph-boundary snapping.
  - *(Code-verified)* `sft.py:198` stores `{"prompt": "", "response": snippet, "source": "stem_replay"}`. In `SFTDataset.__init__` (`sft.py:284-308`), `prompt_ids = []` and `resp_ids = encode_fn(snippet) + [eos_token_id]`, so `targets` masks zero content tokens (`targets[0] = resp_ids[1]`, `valid_len - 1` supervised targets up to `<|eos|>` if `len(resp_ids) <= 513`).
  - *(Log-verified)* Stage-1 averages `54,104,334 / 52,012 ≈ 1,040` tokens/doc (`nexus_20m_stem_main_report.json:21-22`), while `text[:1600]` spans `~350–450` tokens (`~100%` supervised) vs `215.34` overall average supervised tokens/example (`242,689 / 1,127`, `ORIGINAL_REQUEST.md:48`). Because `F.cross_entropy` averages across all non-`-100` tokens in a batch, `stem_replay`'s `15.54%` example share (`3,500 / 22,527`) exerts substantially higher than `15.54%` token-gradient weight—and teaches the model to emit `<|eos|>` after arbitrary truncated prose fragments (when `<= 513` tokens) or drops `<|eos|>` entirely (when `> 513` tokens).
  - *(Code-verified)* `build_sft_corpus` (`sft.py:216-240`) builds `sources_meta` with only `smoltalk` and `gsm8k`, omitting `stem_replay` from `manifest["sources"]` despite `counts["stem_replay"] == 3500`.
  - *(Drive-gated uncertainty)* Exact percentage of `stem_replay` snippets ending mid-word/mid-sentence, their exact share of `sft_train.jsonl` supervised tokens, and the fraction exceeding `513` tokens require probing `sft_train.jsonl` + `tokenizer.json` on Drive (§5 Probes A2, A3).
- **Root cause or uncertainty:** `stem_replay` was bolted onto `build_sft_corpus` using raw prefix slicing (`text[:1600]`) and empty-prompt full-sequence supervision inside the same unweighted cross-entropy batch as masked Q&A pairs, without manifest metadata tracking.
- **Severity:** **High**
- **Recommended fix:** (1) Slice `stem_replay` at complete paragraph/sentence boundaries (`<= 1200` chars, never mid-word/mid-sentence); (2) cap `stem_replay` token share to `<= 5–10%` of supervised tokens (e.g., `1,000–1,500` concise paragraphs) or wrap replay with a distinct continuation/document marker (or omit `<|eos|>` if truncated, though sentence-boundary truncation + `<|eos|>` is cleaner); (3) record `stem_replay` (`replay_jsonl` path, hash, `max_kept_records`) in `manifest["sources"]`.
- **Expected impact:** Reduces unprompted essay-continuation drift on short prompts, prevents corrupted mid-sentence `<|eos|>` calibration, and restores accurate dataset provenance in `manifest["sources"]`.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying (a) `stem_replay` snippets end at sentence punctuation (`.`, `!`, `?`) within char/token bounds, (b) `stem_replay` appears in `manifest["sources"]` when `replay_kept > 0`, and (c) replay supervised token fraction stays within configured budget.

---

### Problem 3 (Area 3): Missing Role/Chat Formatting, Unused `<|bos|>`, and Verified `\n\n` Concatenation Seam Mismatch Under `add_prefix_space=False`

- **Evidence:**
  - *(Code-verified)* `tokenizer/train_tokenizer.py:25,51-53` defines `SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]` (`0..3`) and `ByteLevelPreTokenizer(add_prefix_space=False)`. There are zero chat/role tokens (`<|user|>`, `<|assistant|>`, etc.).
  - *(Code-verified)* `nexus/data/shard.py:154` (Stage-1) and `nexus/data/sft.py:284-285` (Stage-2) never prepend `<|bos|>` (`id=2`), leaving token ID `2` untrained across both Stage-1 and Stage-2 (`generate.py:56` / `run_training.py:195` uses `eos_id=3` as `fallback_start_id`).
  - *(Code-verified)* `sft.py:91` formats Q&A as `prompt = f"{q}\n\n"` and `response = a` (stripped via `normalize_text(...).strip()`, `clean.py:47`, so `response` starts with a non-whitespace character unless Markdown indented). `SFTDataset` (`sft.py:284-285`) encodes `prompt` and `response` **separately**: `encode_fn(prompt) + encode_fn(response)`.
  - *(Empirically verified via read-only in-memory `tokenizers` probe)* Under `ByteLevelPreTokenizer(add_prefix_space=False)`, GPT-2 pre-tokenization regex (`\s+(?!\S)|\s+`) behaves asymmetrically at the `\n\n` boundary **whenever `'ĊĊ'` is merged into the BPE vocabulary AND `response` begins with non-whitespace**:
    - `tok.pre_tokenizer.pre_tokenize_str("What is gravity?\n\n")` -> `[..., ('?', ...), ('ĊĊ', ...)]` (trailing `\n\n` at end-of-string is grouped into **one** `'ĊĊ'` pre-token).
    - `tok.pre_tokenizer.pre_tokenize_str("What is gravity?\n\nGravity is a force.")` -> `[..., ('?', ...), ('Ċ', ...), ('Ċ', ...), ('Gravity', ...)]` (`\n\n` followed immediately by non-whitespace `'G'` is split into **two** separate `'Ċ'`, `'Ċ'` pre-tokens because `\s+(?!\S)` stops before the final `\n` preceding `'G'`).
    - Consequently, on our trained in-memory `ByteLevel` BPE tokenizer:
      - `tok.encode("What is gravity?\n\n").tokens` ends with `'ĊĊ'`, and `tok.encode("What is gravity?\n\n").ids + tok.encode("Gravity is a force.").ids` (`len=22`) **does not equal** `tok.encode("What is gravity?\n\nGravity is a force.").ids` (`len=23`, tokens `[..., '?', 'Ċ', 'Ċ', 'G', ...]`).
      - The same mismatch verified for `"Solve for x: 2x + 5 = 15.\n\n"` + `"Subtract 5 from..."` (`sep != concat`, `len=31` vs `32`).
    - Note that because **both** `sft_train.jsonl` and `sft_val.jsonl` pass through `SFTDataset`'s separate encoding (`sft.py:284-285`), this is **not** a train-vs-val split mismatch; rather, it introduces a Stage-1 (joint `'Ċ', 'Ċ', ...` across paragraphs) vs. Stage-2 (separate `'ĊĊ', ...` boundary token) representation novelty, compounded at evaluation time by `cmd_evaluate` (`scripts/run_training.py:198`) omitting `\n\n` entirely.
  - *(Code-verified)* `scripts/run_training.py:198` passes `QUALITATIVE_PROMPTS` raw **without `"\n\n"`** (so inference sees neither `'ĊĊ'` nor `'Ċ', 'Ċ'`), and `sft.py:91` uses bare `\n\n`—the exact paragraph separator used inside Stage-1 documents (`clean.py:46`).
  - *(Drive-gated uncertainty)* Confirm that `'ĊĊ'` is indeed a single merged token ID in Drive `stem_v3_main_tokenizer/tokenizer.json` (`sha256=ae748482...`) via §5 Probe T1.
- **Root cause or uncertainty:** `SFTDataset` tokenizes `prompt` and `response` independently under `ByteLevel(add_prefix_space=False)` across a bare `\n\n` separator that triggers GPT-2 `\s+(?!\S)` boundary merging in `tok.encode(prompt)` (when `'ĊĊ'` is in vocab) but not in `tok.encode(prompt + response)` (or Stage-1 pretraining text), while lacking unambiguous role delimiters (`Question:`/`Answer:` or chat tokens).
- **Severity:** **High**
- **Recommended fix:** Replace bare `f"{q}\n\n"` with explicit, seam-invariant role formatting—specifically `prompt = f"Question: {q}\nAnswer:"` paired with `response = f" {a}"` (or `prompt = f"Question: {q}\nAnswer:\n"` paired with `response = a`) if keeping the frozen Stage-1 `ae748482...` vocabulary without resizing embeddings (or dedicated special tokens if resizing embeddings is approved). **Avoid** trailing-space prompts like `f"Question: {q}\nAnswer: "` + `a`: empirical `ByteLevel(add_prefix_space=False)` probing confirms `tok.encode("...Answer: ").tokens` ends with `(':', 'Ġ')` while `tok.encode("...Answer: Gravity").tokens` merges `Ġ` onto `'ĠGravity'` (`eq=False`), whereas `prompt = f"Question: {q}\nAnswer:"` + `response = f" {a}"` and `prompt = f"Question: {q}\nAnswer:\n"` + `response = a` both satisfy `tok.encode(prompt + response).ids == tok.encode(prompt).ids + tok.encode(response).ids` (`eq=True`). Enforce the exact same prompt formatter in both `SFTDataset` and `cmd_evaluate` / inference.
- **Expected impact:** Eliminates the `\n\n` pre-tokenization discrepancy between Stage-1 prose, Stage-2 SFT training, and inference, giving the `17.47M` model an unambiguous transition cue into direct Q&A answering.
- **Verification test:** Add a tokenizer seam test in `tests/test_sft_pipeline.py` and `tests/test_tokenizer.py` asserting `tok.encode(prompt + response).ids == tok.encode(prompt).ids + tok.encode(response).ids` across representative SFT pairs, and verifying `cmd_evaluate` applies the identical prompt wrapper.

---

### Problem 4 (Area 1): `smoltalk` Unshuffled Sequential Streaming, Permissive `None` Metadata Pass-Through, First-Turn-Only Extraction, Code Exclusion & Complexity Mismatch

- **Evidence:**
  - *(Log-verified)* `smoltalk` accounts for `12,000 / 22,527 = 53.27%` of the Stage-2 SFT corpus (`ORIGINAL_REQUEST.md:47`).
  - *(Code-verified)* `nexus/data/sft.py:150` streams `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`, `train`) sequentially (`for raw_idx, rec in enumerate(rows): if kind == "smoltalk" and raw_idx >= target * 12: break`) with **zero shuffling** (`shuffle_buffer_size` is unused in `sft.py`, unlike Stage-1 `source.py:77-112`).
  - *(Code-verified)* `sft.py:52-57`: `if quality is not None and str(quality) not in {"good", "very_good"}: return None` and `if category is not None and str(category) not in _SFT_SMOLTALK_CATEGORIES: return None` silently **pass** any record where `quality is None` or `category is None`.
  - *(Code-verified)* `sft.py:64-69` breaks after the **first** `user -> assistant` message pair, discarding all subsequent turns in multi-turn conversations.
  - *(Code-verified)* `sft.py:89` (`if "```" in q or "```" in a: return None`) rejects every Q&A pair containing fenced code blocks, systematically pruning concrete CS/programming/algorithm examples (affecting prompts like `"An algorithm is"` and `"How does binary search work?"`).
  - *(Log-verified)* The first three samples printed from `sft_train.jsonl` (`ORIGINAL_REQUEST.md:47`) are: Sample 0 (calculus real function proof/analysis), Sample 1 (1,000-employee survey confidence interval), and Sample 2 (conditional probability). This reflects advanced, verbose Magpie synthetic phrasing rather than concise elementary/high-school STEM definitions matching `QUALITATIVE_PROMPTS` (`scripts/run_training.py:20-39`) and `14.20M` core block parameters.
  - *(Drive-gated uncertainty)* Exact `smoltalk` category mix, fraction of `quality is None`/`category is None` pass-throughs, rejection breakdown (`rejected["smoltalk"]`), and rate of verbose Magpie conversational filler (`"Sure..."`, `"Certainly..."`) require reading `sft_train.jsonl` and `stem_v3_sft_manifest.json` on Drive (§5 Probes A1, A4).
- **Root cause or uncertainty:** `build_sft_corpus` streams an unshuffled Hugging Face prefix with permissive `None` metadata guards and a coarse ` ``` ` filter on `smol-magpie-ultra` without domain/difficulty balancing or conciseness filtering.
- **Severity:** **High**
- **Recommended fix:** (1) Require `quality in {"good", "very_good"}` and `category in _SFT_SMOLTALK_CATEGORIES` strictly (reject `None` rather than passing it); (2) apply deterministic reservoir/buffer shuffling (matching `source.py:77-112`) across a larger raw scan window; (3) curate concise, introductory/high-school STEM Q&A examples (and allow inline/short code snippets or CS explanations without dropping all ` ``` ` records indiscriminately, or replace fenced code with indented/plain algorithm steps); (4) enforce response conciseness matching `NEXUS-20M`'s `512`-token context.
- **Expected impact:** Prevents sequential topic skew, eliminates unvetted `None`-metadata leakage, recovers CS algorithm Q&A coverage, and aligns training register with `NEXUS-20M`'s capacity and target educational use case.
- **Verification test:** Unit tests in `tests/test_sft_pipeline.py` asserting `extract_qa_pair({"messages": ...}, "smoltalk")` returns `None` when `quality` or `category` is missing/`None`, plus a distribution check on shuffled vs unshuffled streams.

---

### Problem 5 (Area 1): Exact-Only Deduplication (`ExactDeduplicator`) & Zero Leakage Check Against `QUALITATIVE_PROMPTS` or Stage-1 `val.jsonl`

- **Evidence:**
  - *(Code-verified)* `nexus/data/deduplicate.py:10-30` and `nexus/data/sft.py:124,157-161` deduplicate solely by 128-bit truncated SHA-256 of whitespace-collapsed `f"{prompt}{response}"`.
  - *(Empirically verified via read-only Python probe)* Calling `ExactDeduplicator(normalize_whitespace=True)` confirms that identical `prompt` with a distinct `response` (`"What is gravity?\n\nGravity is a force."` vs `"What is gravity?\n\nGravity attracts masses."`) returns `is_duplicate == False`—allowing identical questions with variant answers to split across `sft_train.jsonl` and `sft_val.jsonl`.
  - *(Code-verified)* `sft.py` runs **zero** deduplication or fuzzy/substring overlap checks against `QUALITATIVE_PROMPTS` (`scripts/run_training.py:20-39`, which include exact benchmark templates like `"What is the Pythagorean theorem?"`, `"Solve for x: 2x + 5 = 15."`, and `"If a car travels 60 km per hour for 2.5 hours, how far does it go?"`) and **zero** check against Stage-1 `stem_v3_main_data/splits/val.jsonl`.
  - *(Drive-gated uncertainty)* Actual rate of prompt-collision across `sft_train.jsonl` / `sft_val.jsonl`, near-duplicate rate (`MinHash` / Jaccard), and exact/fuzzy overlap with the 16 `QUALITATIVE_PROMPTS` require inspecting `sft_train.jsonl` and `sft_val.jsonl` on Drive (§5 Probes A6, A7).
- **Root cause or uncertainty:** `ExactDeduplicator` was reused verbatim from Stage-1 document deduplication (where only `text` exists) without prompt-level split grouping (`assign_split` keyed on `prompt` digest rather than `prompt + response`), near-duplicate filtering, or held-out eval decontamination.
- **Severity:** **Medium**
- **Recommended fix:** (1) Key `assign_split` on the normalized `prompt` digest (for Q&A pairs) so all variants of the same question land in the same split; (2) add normalized prompt-stem / n-gram near-duplicate filtering; (3) add an explicit decontamination gate rejecting any `sft_train` / `sft_val` record overlapping `QUALITATIVE_PROMPTS` (or held-out benchmark questions) and Stage-1 `val.jsonl`.
- **Expected impact:** Prevents same-prompt train/val leakage and ensures qualitative/benchmark prompts measure true generalization rather than memorized training questions.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying two records with the same `prompt` and different `response` always receive the same `assign_split` output, and that any record matching a `QUALITATIVE_PROMPTS` normalized string/stem is excluded.

---

### Problem 6 (Area 1): `gsm8k` Stream Exhaustion Shortfall (`7,027` vs `target=7,500`)

- **Evidence:**
  - *(Log-verified)* Colab dataset build output (`ORIGINAL_REQUEST.md:47`) logs `Streaming SFT source=gsm8k (target=7500)...` followed by `counts={'smoltalk': 12000, 'gsm8k': 7027, 'stem_replay': 3500}`—a `473`-row shortfall (`93.69%` of target), making `gsm8k` `31.19%` of the corpus (`7,027 / 22,527`).
  - *(Code-verified)* `sft.py:139` streams `openai/gsm8k` (`main`, `train` split, whose published Hugging Face `train` split size is `7,473` rows—already below `target=7,500` before any filtering) through `extract_qa_pair` (`max_prompt_chars=400`, `max_response_chars=1400`, `len(q) >= 10`, `len(a) >= 25`, `"```"` check) and `ExactDeduplicator`.
  - *(Drive-gated uncertainty)* The exact breakdown between `openai/gsm8k` `train` split exhaustion (`7,473 - 7,027 = 446` filtered/deduped vs `7,500` target) — i.e., `rejected["gsm8k"]` vs `duplicates_dropped` — is stored in `stem_v3_sft_manifest.json` on Drive (§5 Probe A1).
- **Root cause or uncertainty:** `prepare_sft.py:17` sets `--gsm8k-target 7500` slightly above `openai/gsm8k` `train` split size (`7,473`), and `max_response_chars=1400` / `max_prompt_chars=400` / deduplication drop ~`446` rows without logging a shortfall warning or supplementing with compatible elementary math Q&A.
- **Severity:** **Medium**
- **Recommended fix:** Align `gsm8k_target` with realistic post-filter yield (or log an explicit warning when `kept < target`), inspect the ~`446` rejected GSM8K rows via Probe A1 to verify whether `max_response_chars=1400` unnecessarily drops valid multi-step solutions that still fit in `512` tokens, and supplement elementary arithmetic word problems from curated STEM Q&A if higher math ratio is desired.
- **Expected impact:** Prevents silent target shortfalls and ensures math examples are filtered by token budget (`<= 512` tokens) rather than an arbitrary `1400`-char heuristic.
- **Verification test:** Check `stem_v3_sft_manifest.json` via Probe A1 and add a manifest assertion / warning in `build_sft_corpus` when `kept < target`.

---

### Problem 7 (Area 3): `8k` ByteLevel BPE Subword & Multi-Digit Number Fragmentation Inside `512`-Token Context

- **Evidence:**
  - *(Code-verified)* `tokenizer/train_tokenizer.py:40,52` trains an `8,000`-vocab `BPE` model with `ByteLevelPreTokenizer(add_prefix_space=False)` on Stage-1 pretraining prose (`stem_v3_main_data/splits/train.jsonl`), reused without modification in Stage-2 (`tokenizer_sha256=ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`, `ORIGINAL_REQUEST.md:48` and `nexus_20m_stem_main_report.json:17`).
  - *(Empirically verified via read-only in-memory `tokenizers` probe)* `ByteLevelPreTokenizer(add_prefix_space=False)` keeps contiguous digit runs together as single pre-tokens (`'12345 + 67890 = 80235'` -> `['12345', 'Ġ+', 'Ġ67890', 'Ġ=', 'Ġ80235']`), so BPE merges depend entirely on corpus number frequency—splitting uncommon multi-digit numbers arbitrarily while merging common ones (`10`, `12`, `100`).
  - *(Log-verified + Code-verified)* At `vocab_size=8000` (260 base symbols + `7,740` merges), multi-syllable STEM terms and long equations expand token counts, while `SFTDataset` (`sft.py:293`) hard-truncates `(prompt_ids + resp_ids)[:513]`, silently stripping `<|eos|>` whenever an example (`smoltalk <= 1800` chars or `stem_replay <= 1600` chars) exceeds `513` tokens.
  - *(Drive-gated uncertainty)* Actual token-length percentiles (`p50`, `p90`, `p95`, `p99`, `max`), exact `% > 513` (EOS-truncated) rate per source, and exact tokenization of `GSM8K` numbers/operators (`<<`, `Final Answer:`, `60`, `2.5`, `150`, `2x + 5 = 15`) on Drive `tokenizer.json` (`ae748482...`) require §5 Probe T2.
- **Root cause or uncertainty:** Reusing a small `8k` Stage-1 prose BPE without digit splitting (`\p{N}{1}` or `\p{N}{1,3}`) or token-length-aware SFT curation forces arithmetic to learn inconsistent multi-digit subword merges and risks exceeding `span=513` on `1600–1800`-char records.
- **Severity:** **Medium**
- **Recommended fix:** Keep the frozen Stage-1 `8k` tokenizer for Stage-2.x compatibility (to preserve Stage-1 pretrained embeddings), but filter/curate Stage-2 SFT records by **actual token count** (`len(prompt_ids) + len(resp_ids) + 1 <= 512`, guaranteeing `<|eos|>` preservation) rather than character limits (`400`/`1400`/`1600`). For any future Stage-1 pretrain/tokenizer rebuild, evaluate single-digit or 1–3-digit pre-tokenization splitting and `16k` vocab.
- **Expected impact:** Eliminates silent `<|eos|>` truncation caused by BPE expansion on math/STEM text without invalidating Stage-1 pretrained weights.
- **Verification test:** Run Probe T2 on Drive to measure current `>513` truncation rate, and assert in `SFTDataset` / `build_sft_corpus` that `0` kept SFT examples exceed `context_length + 1` tokens when `--tokenizer-json` is provided (or report exact truncation count).

---

## 5. Read-Only Colab / Google Drive Probes (To Resolve Drive-Gated Uncertainties)

Run the following **strictly read-only** Python script in Colab after mounting Drive (`/content/drive/MyDrive/nexus-llm-runs/`). It modifies zero files and outputs every Drive-gated metric referenced in §4:

```python
import json, re
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from nexus.data.deduplicate import text_digest
from scripts.run_training import QUALITATIVE_PROMPTS

ROOT = Path("/content/drive/MyDrive/nexus-llm-runs")
SFT_DIR = ROOT / "stem_v3_sft_data"
MANIFEST = json.loads((ROOT / "stem_v3_sft_manifest.json").read_text(encoding="utf-8"))
TOK = Tokenizer.from_file(str(ROOT / "stem_v3_main_tokenizer" / "tokenizer.json"))
CTX = 512

# Probe A1: Manifest rejection & dedup totals
print("A1 manifest rejected:", MANIFEST.get("rejected"), "dups_dropped:", MANIFEST.get("duplicates_dropped"))
print("A1 manifest sources:", [s.get("dataset_name") for s in MANIFEST.get("sources", [])])

def load_rows(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

train_rows = load_rows(SFT_DIR / "sft_train.jsonl")
val_rows = load_rows(SFT_DIR / "sft_val.jsonl")

# Probe A2: Exact source breakdown & token counts in sft_train and sft_val (matching SFTDataset truncation/skip rules)
SPAN = CTX + 1
MAX_PROMPT = SPAN - min(16, max(2, SPAN // 2))  # 497 for CTX=512
for name, rows in [("sft_train", train_rows), ("sft_val", val_rows)]:
    src_counts = Counter(r["source"] for r in rows)
    tok_lens = Counter()
    over_513 = Counter()
    mid_cut_replay = 0
    for r in rows:
        s = r["source"]
        p_ids = TOK.encode(r.get("prompt", "")).ids
        r_ids = TOK.encode(r["response"]).ids + [TOK.token_to_id("<|eos|>")]
        eff_p = min(len(p_ids), MAX_PROMPT)
        tot = eff_p + len(r_ids)
        valid_len = min(tot, SPAN)
        if valid_len <= eff_p + 1:
            continue
        tok_lens[s] += (valid_len - 1) - max(0, eff_p - 1)
        if tot > SPAN:
            over_513[s] += 1
        if s == "stem_replay" and not r["response"].rstrip().endswith((".", "!", "?", '"', ")")):
            mid_cut_replay += 1
    print(f"A2/A3 {name}: counts={dict(src_counts)}, supervised_toks={dict(tok_lens)}, >513_eos_dropped={dict(over_513)}, replay_mid_cut={mid_cut_replay}")

# Probe A4: Smoltalk Magpie conversational filler & length stats
filler_re = re.compile(r"^(sure|certainly|of course|great question|here('s| is))", re.I)
smol_train = [r for r in train_rows if r["source"] == "smoltalk"]
print("A4 smoltalk filler starts:", sum(1 for r in smol_train if filler_re.match(r["response"])))

# Probe A5: Stage-1 train/val overlap with sft_train and sft_val
s1_train_digests = {text_digest(json.loads(l)["text"][:1600]) for l in (ROOT / "stem_v3_main_data/splits/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
s1_val_rows = [json.loads(l)["text"] for l in (ROOT / "stem_v3_main_data/splits/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
s1_val_digests = {text_digest(t) for t in s1_val_rows} | {text_digest(t[:1600]) for t in s1_val_rows}
sft_val_replay = [r for r in val_rows if r["source"] == "stem_replay"]
print("A5 sft_val stem_replay count:", len(sft_val_replay), "matching s1_train[:1600]:", sum(1 for r in sft_val_replay if text_digest(r["response"]) in s1_train_digests))
print("A5 sft_train matching s1_val (full or [:1600]):", sum(1 for r in train_rows if text_digest(r["response"]) in s1_val_digests or text_digest(r["prompt"] + r["response"]) in s1_val_digests))
print("A5 sft_val matching s1_val (full or [:1600]):", sum(1 for r in val_rows if text_digest(r["response"]) in s1_val_digests or text_digest(r["prompt"] + r["response"]) in s1_val_digests))

# Probe A6/A7: Same-prompt train/val collisions & QUALITATIVE_PROMPTS overlap (prompt-only to avoid prose false positives)
train_prompts = {text_digest(r["prompt"]) for r in train_rows if r["prompt"]}
val_prompt_hits = sum(1 for r in val_rows if r["prompt"] and text_digest(r["prompt"]) in train_prompts)
all_sft_prompts = [r.get("prompt", "") for r in train_rows + val_rows if r.get("prompt")]
qp_hits = {qp: sum(1 for p in all_sft_prompts if qp.lower().rstrip(".?!") in p.lower()) for qp in QUALITATIVE_PROMPTS}
print("A6 same-prompt train/val collisions:", val_prompt_hits)
print("A7 QUALITATIVE_PROMPTS prompt-only substring hits:", qp_hits)

# Probe T1/T2: Drive tokenizer.json '\n\n' seam & numeric tokenization
print("T1 'ĊĊ' id:", TOK.token_to_id("ĊĊ"))
p, r = "Solve for x: 2x + 5 = 15.\n\n", "Subtract 5 from both sides."
print("T1 seam equal?:", TOK.encode(p).ids + TOK.encode(r).ids == TOK.encode(p + r).ids, TOK.encode(p).tokens[-3:], TOK.encode(p + r).tokens[len(TOK.encode(p).tokens)-2:len(TOK.encode(p).tokens)+3])
for num in ["12", "18", "60", "2.5", "150", "12345", "67890"]:
    print(f"T2 {num!r} -> {TOK.encode(num).tokens}")
```

---

## 6. Stage-3 Test Seam Impact Notes

Implementing the recommended fixes in §4 will intentionally change behavior currently locked by existing unit tests:
- `tests/test_sft_pipeline.py:29-32` explicitly asserts `extract_qa_pair(good, "smoltalk") == ("What is the Pythagorean theorem?\n\n", ...)` and lines `64-71` assert masking indices for `prompt` vs empty-prompt `stem_replay`. Switching from `f"{q}\n\n"` to seam-invariant role markers (`prompt=f"Question: {q}\nAnswer:"` + `response=f" {a}"`, or `prompt=f"Question: {q}\nAnswer:\n"` + `response=a`) or enforcing `quality`/`category` non-`None` checks will require updating those test fixtures in the same Stage-3 change (after project owner approval).
- `tests/test_tokenizer.py:20-51` tests round-trip decoding on `ByteLevelPreTokenizer(add_prefix_space=False)`; any future tokenizer rebuild (e.g., adding role tokens or digit pre-tokenization) must preserve UTF-8 round-trip invariants and update `tokenizer_sha256` provenance checks.
