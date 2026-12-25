# NEXUS-LLM Stage-3 Improvement Proposal (`IMPROVEMENT_PROPOSAL.md`)

**Status:** **PROPOSED ONLY — AWAITING PROJECT OWNER APPROVAL.**  
**Preservation Verification:** Zero edits have been made to `nexus/`, `tokenizer/`, `scripts/`, `configs/`, `notebooks/`, `tests/`, `experiments/`, checkpoints, tokenizer files, or datasets; all `43/43` existing `pytest` tests pass untouched; zero training or dataset builds have been started.

---

## 1. Strategic Summary & Phased Stage-3 Roadmap

Stage-2 (`nexus-20m-stem-sft`, `17,465,088` params, `val_loss=1.8064`) showed monotonic validation improvement while failing qualitatively because of **leakage (`F1`)**, **silent `<|eos|>` truncation (`F2`)**, **prompt format mismatch (`F3`)**, **metric blindness (`F4`–`F5`)**, **unaligned `stem_replay`/`smoltalk` curation (`F6`–`F8`)**, **prompt-penalizing repetition penalty (`F9`)**, and **`14.20M`-core capacity bounds (`F11`)**.

The Stage-3 plan is structured into **five sequential, reversible phases (`P0` → `P4`)**, starting with zero-training diagnostics before touching data, training pipelines, evaluation gates, or optional capacity/RAG extensions:

| Phase | Scope | Retraining Required? | Key Deliverables & Reversibility |
| :--- | :--- | :---: | :--- |
| **P0** | **Read-Only Drive Probes & Zero-Retrain Inference Diagnostics** | **No** | Run Probes `P-D1..P-D6` on Drive (`best_val.pt`, `sft_*.jsonl`, `tokenizer.json`) + zero-retrain A/B eval (`f"{q}\n\n"`, `T=0.0`, `rep_penalty=1.0`, `max_new_tokens=256`). Zero code or checkpoint mutations. |
| **P1** | **SFT Data Curation, Deduplication & Leakage Elimination** | Data rebuild only (reuses Stage-1 checkpoint) | Eliminate Stage-1 `train.jsonl` → `sft_val.jsonl` leak; snap `stem_replay` to sentence boundaries (`<=5–10%` token share); tighten `smoltalk` filtering & shuffling; group splits by `prompt`; decontaminate eval prompts. |
| **P2** | **SFT Pipeline, EOS/Truncation & Chat-Formatting Fixes** | Stage-2 SFT retrain (`~13 min` on T4 from Stage-1 `best_val.pt`) | Token-budget filtering (`<=512` w/ guaranteed `<|eos|>`); unified seam-verified `format_sft_prompt` (`Question: {q}\nAnswer:` + `" "` response prefix, or `\n` separator); `--init-from` hash/config guard; smoothed train loss; generated-only repetition penalty. |
| **P3** | **Evaluation Harness, Capability & Forgetting Gates** | No (runs against Stage-2 & Stage-3 checkpoints) | Split Q&A vs Stage-1 continuation suites; paired greedy `T=0.0` + multi-seed sampled decode; `max_new_tokens=256`; `stopped_on_eos` + `repeat_4gram`; per-source `val_loss` + GSM8K exact-match + Stage-1 retention gate; `--batch-size 32` parity. |
| **P4** | **Capacity, Tokenization & Grounded-RAG Tradeoffs (`17.47M–20M`)** | Optional (RAG = **No**; Tokenizer/Stage-1 = **Full Retrain**) | Concrete architectural tradeoff decision: keep `17.47M` ONNX footprint + add local BM25/TF-IDF STEM RAG (recommended for factuality) vs digit-split `16k` tokenizer + Stage-1 retrain. |

---

## 2. Detailed Stage-3 Proposals (Mandatory 6-Field Specification)

### Phase P0 — Zero-Training Inference/Eval Diagnostics & Drive Read-Only Probes

#### P0.1 — Execute Read-Only Drive Diagnostic Probes (`P-D1`–`P-D6`) & Zero-Retrain A/B Inference Check
- **Evidence:**
  - `sft_train.jsonl`, `sft_val.jsonl`, `stem_v3_sft_manifest.json`, `tokenizer.json`, `best_val.pt`, `metrics.jsonl`, and `eval_report.json` reside solely on Google Drive (`/content/drive/MyDrive/nexus-llm-runs/`).
  - `scripts/run_training.py:198` omits `"\n\n"` used in `nexus/data/sft.py:91`, `notebooks/nexus_colab_training.ipynb:712, 770-778` uses `EVAL_MAX_NEW=96`, `T=0.6`, `rep_penalty=1.15`, and `generate.py:88-90` penalizes prompt tokens.
- **Root cause or uncertainty:** Without running read-only Probes `P-D1..P-D6`, exact Drive magnitudes (`% >513` EOS-dropped rows, `val_loss` excluding leaked `stem_replay`, `eval_report.json` `96`-cap hit rate, Stage-1 perplexity drift, and `f"{q}\n\n"` + `T=0.0` + `rep_penalty=1.0` completion delta) remain bounded uncertainties.
- **Severity:** **Critical** (required to quantify baseline before Stage-3 changes).
- **Recommended fix:** Run the read-only Python probe script from `STAGE2_DIAGNOSTIC_REPORT.md` Section 5 in Colab (zero repo/artifact mutations; no test seams touched).
- **Expected impact:** Separates inference-time defects (missing `\n\n`, `rep_penalty=1.15`, `T=0.6`, `max_new_tokens=96`) from training-time defects (EOS truncation, replay dilution, capacity) on the existing `best_val.pt` in under 5 minutes.
- **Verification test / pass criteria:** Complete telemetry printout for `P-D1..P-D6` recorded before any Stage-3 code PR is merged.

---

### Phase P1 — SFT Data Curation, Deduplication & Leakage Elimination

#### P1.1 — Eliminate Stage-1 `train.jsonl` → `sft_val.jsonl` Leakage & Fix `stem_replay` Slicing/Budget
- **Evidence:**
  - `notebooks/nexus_colab_training.ipynb:516` passes Stage-1 `train.jsonl` (`~5.45` epochs in `nexus_20m_stem_main_report.json:12,22`) to `--replay-jsonl`.
  - `nexus/data/sft.py:191, 194-208` slices `text[:1600]` mid-sentence, sets `prompt=""`, assigns `~5%` (`~175` docs, `~100%` supervised tokens) into `sft_val.jsonl`, and omits `stem_replay` from `manifest["sources"]` (`sft.py:216-240`).
- **Root cause or uncertainty:** `build_sft_corpus` applies `assign_split` (`0.05` val) to `replay_jsonl` instead of restricting Stage-1 training replay to `sft_train.jsonl`, while raw `text[:1600]` teaches mid-sentence `<|eos|>` and over-weights essay continuation in `F.cross_entropy`.
- **Severity:** **Critical**
- **Recommended fix:**
  1. Route `--replay-jsonl` (from Stage-1 `train.jsonl`) strictly to `sft_train.jsonl` only (`0` rows to `sft_val.jsonl`). If replay validation is desired, draw from Stage-1 `val.jsonl` via an explicit `--replay-val-jsonl` flag or evaluate Stage-1 shards separately.
  2. Replace `text[:1600]` with sentence-boundary-aligned complete passages (`<= 1,000–1,200` chars) and cap replay to `<= 5–10%` of supervised training tokens (e.g., `1,000–1,500` clean passages).
  3. Add `stem_replay` provenance entry to `manifest["sources"]`.
  - **Affected test seams:** `tests/test_sft_pipeline.py:68-71` (if `prompt=""` replay formatting/masking changes) and `tests/test_sft_pipeline.py:129-142` (`build_sft_corpus` integration assertions).
- **Expected impact:** Removes `~175` memorized Stage-1 docs from `sft_val.jsonl`, stops mid-sentence `<|eos|>` corruption, and eliminates unprompted textbook continuation drift on Q&A prompts.
- **Verification test / pass criteria:** `tests/test_sft_pipeline.py` asserts `0` `--replay-jsonl` rows in `sft_val.jsonl`, `find_leakage(stage1_train_texts, sft_val_texts) == 0`, sentence-terminal punctuation before `<|eos|>` on `stem_replay`, and `stem_replay` listed in `manifest["sources"]`.

---

#### P1.2 — Prompt-Keyed Splitting, Near-Duplicate Filtering & Benchmark Decontamination
- **Evidence:**
  - `nexus/data/deduplicate.py:10-30` and `nexus/data/sft.py:157-161` deduplicate and split on `f"{prompt}{response}"`, allowing identical `prompt` with distinct `response` across `sft_train`/`sft_val` (verified locally on `ExactDeduplicator`).
  - Zero overlap check runs against `QUALITATIVE_PROMPTS` (`scripts/run_training.py:20-39`) or Stage-1 `val.jsonl`.
- **Root cause or uncertainty:** Document-level Stage-1 split logic was reused without Q&A prompt grouping or eval decontamination.
- **Severity:** **Medium**
- **Recommended fix:** Key `assign_split` on normalized `prompt` digest for Q&A pairs, add normalized 5-gram / MinHash near-duplicate filtering, and filter out any SFT record matching normalized strings or high token-Jaccard (`>= 0.7`) against `QUALITATIVE_PROMPTS`, held-out GSM8K `test`, or Stage-1 `val.jsonl`.
  - **Affected test seams:** `tests/test_sft_pipeline.py` (new split-grouping & decontamination tests) and `tests/test_data_pipeline.py` (preserving existing `ExactDeduplicator` API compatibility).
- **Expected impact:** Guarantees zero same-prompt train/val leakage and zero benchmark prompt memorization.
- **Verification test / pass criteria:** Unit test confirms two Q&A rows with identical `prompt` and different `response` always map to the same split, and any overlap with `QUALITATIVE_PROMPTS` is rejected.

---

#### P1.3 — `smoltalk` Strict Metadata, Buffer Shuffling, CS-Explanation Recovery & Capacity-Aligned Curation
- **Evidence:**
  - `nexus/data/sft.py:52-57, 64-69, 89, 150` streams `smoltalk` (`12,000` rows, `53.27%`) unshuffled (`raw_idx < 144,000`), passes `quality=None`/`category=None`, keeps only turn 1, drops all ` ``` ` code-fenced answers, and includes verbose college-level Magpie prompts (`ORIGINAL_REQUEST.md:47`, Sample docs 0–2).
  - `gsm8k` yielded `7,027` rows vs `target=7,500` (`sft.py:139`).
- **Root cause or uncertainty:** Permissive `None` guards + sequential unshuffled prefix + blanket ` ``` ` rejection skew the corpus toward verbose advanced prose unsuitable for `14.20M` core weights while pruning CS/algorithm examples.
- **Severity:** **High**
- **Recommended fix:**
  1. Require `quality in {"good", "very_good"}` and `category in _SFT_SMOLTALK_CATEGORIES` strictly (reject `None`).
  2. Apply deterministic buffer shuffling (`seed=42`, matching `nexus/data/source.py:77-112`) across a wider scan window.
  3. Enforce response conciseness matching `NEXUS-20M`'s `512`-token context and `14.20M`-core capacity (prioritize clear, concise STEM definitions & 1–2 step math explanations; replace blanket ` ``` ` rejection with code-fence stripping or short plain-text algorithm explanations).
  4. Align `gsm8k_target` with realistic post-filter yield (log warning if `kept < target`) and filter by token count (`<= 512`) rather than `1400`-char truncation.
  - **Affected test seams:** `tests/test_sft_pipeline.py:17-40` (`extract_qa_pair` fixtures if `quality`/`category` or code-block handling changes).
- **Expected impact:** Eliminates `None`-metadata leakage and topic skew, restores CS/algorithm coverage (`"binary search"`, `"algorithm"`), and matches training complexity to `NEXUS-20M`.
- **Verification test / pass criteria:** Unit tests verify `extract_qa_pair` rejects `quality=None`/`category=None`, shuffled stream yields diverse categories, and manifest logs explicit shortfall warnings if any source falls below target.

---

### Phase P2 — SFT Pipeline, EOS/Truncation & Chat-Formatting Fixes

#### P2.1 — Eliminate Silent `<|eos|>` & Prompt Truncation in `build_sft_corpus` / `SFTDataset`
- **Evidence:**
  - `nexus/data/sft.py:277-296` sets `span = 513`, `max_prompt = 497`, slices `prompt_ids[:497]`, and slices `(prompt_ids + resp_ids)[:513]`, silently removing `<|eos|>` whenever total tokens `> 513` (confirmed by local `SFTDataset` synthetic probe).
- **Root cause or uncertainty:** Character-only curation (`400`/`1400`/`1600` chars) allows BPE expansion past `513` tokens, and `SFTDataset` truncates instead of filtering or guaranteeing `<|eos|>`.
- **Severity:** **Critical**
- **Recommended fix:** Pass `tokenizer.json` to `build_sft_corpus` (or `prepare_sft.py`, which already loads `tokenizer_config.json`) to filter out any example where `len(prompt_ids) + len(resp_ids) + 1 > context_length + 1` during curation, and add a `drop_truncated: bool = True` guard in `SFTDataset` (logging `dropped_overlong` and `skipped_short` counts) so `<|eos|>` is **never** silently dropped.
  - **Affected test seams:** `tests/test_sft_pipeline.py:42-72, 129-142` (`SFTDataset` overlong-handling tests + `build_sft_corpus` optional `encode_fn` parameter preserving backward compatibility when `None`).
- **Expected impact:** 100% of training and validation examples carry an intact `<|eos|>` target, eliminating unstopped rambling caused by missing EOS supervision.
- **Verification test / pass criteria:** `tests/test_sft_pipeline.py` asserts every sample in `SFTDataset` has `eos_token_id` in `targets` (`(tgt == eos_id).sum() == 1`) and `dropped_overlong == 0` on curated Stage-3 data.

---

#### P2.2 — Unified Seam-Consistent SFT Prompt Template (`format_sft_prompt`)
- **Evidence:**
  - `nexus/data/sft.py:91` uses `f"{q}\n\n"`, `scripts/run_training.py:198` omits `"\n\n"`, and our in-memory `ByteLevel(add_prefix_space=False)` probe proved `tok.encode(prompt).ids + tok.encode(response).ids != tok.encode(prompt + response).ids` (`'ĊĊ'` vs `'Ċ', 'Ċ'`).
- **Root cause or uncertainty:** Bare `"\n\n"` triggers asymmetric GPT-2 pre-tokenization across the `prompt`/`response` split, collides with Stage-1 paragraph breaks (`clean.py:46`), and is not enforced by a shared inference formatter.
- **Severity:** **Critical**
- **Recommended fix:** Introduce a canonical `format_sft_prompt(question: str) -> str` helper in `nexus/data/sft.py` using a seam-invariant boundary under `ByteLevel(add_prefix_space=False)`—specifically `prompt = f"Question: {q}\nAnswer:"` paired with `response = f" {a}"` (or `prompt = f"Question: {q}\nAnswer:\n"` paired with `response = a`; do **not** put a trailing space in `prompt`, because `"Answer: "` + `"Gravity..."` breaks `tok.encode(prompt + response).ids == tok.encode(prompt).ids + tok.encode(response).ids`)—and call the exact same formatter in `extract_qa_pair`, `cmd_evaluate`, and any inference wrapper.
  - **Affected test seams:** `tests/test_sft_pipeline.py:29-32` currently asserts `(f"{q}\n\n", ...)` and **must be updated** to match `format_sft_prompt(q)` upon Stage-3 approval; `tests/test_tokenizer.py` gains a concatenation-seam invariance test.
- **Expected impact:** Unifies training, validation, and inference conditioning with zero `\n\n` boundary mismatch and an explicit Q&A transition cue.
- **Verification test / pass criteria:** `tok.encode(prompt + response).ids == tok.encode(prompt).ids + tok.encode(response).ids` across 100% of curated SFT pairs, and `cmd_evaluate` calls `format_sft_prompt`.

---

#### P2.3 — Scope `_apply_repetition_penalty` to Generated Tokens Only & Guard `--init-from` / `GradScaler`
- **Evidence:**
  - `nexus/evaluation/generate.py:34-43, 88-90` penalizes all tokens in `idx_cond` (including prompt tokens), verified by synthetic probe to flip argmax on prompt token `0` (`5.0 -> 4.3478 < 4.5`) before step 1, and locked by `tests/test_generation.py:69-83`.
  - `nexus/training/train.py:117-118` discards `ckpt["tokenizer_sha256"]` and `ckpt["model_config"]` on `--init-from`; `train.py:179-188` logs single-batch `last_train_loss` and omits `GradScaler` telemetry.
- **Root cause or uncertainty:** Prompt-inclusive repetition penalty harms entity/digit reuse; unvalidated `--init-from` risks silent tokenizer/shape mismatch; unsmoothed `last_train_loss` hides training dynamics.
- **Severity:** **High** (`generate.py`) / **Medium** (`train.py`)
- **Recommended fix:**
  1. Add `penalty_scope: str = "generated"` (default `"generated"`, slicing `idx_cond[:, prompt_len:]`) in `generate_tokens`, keeping `"all"` only if explicitly requested for legacy comparison; default `repetition_penalty=1.0` for greedy eval. **Sampling caveat:** Note that even with `penalty_scope="generated"`, `repetition_penalty=1.15` during `T=0.6` sampled evaluation still penalizes repeated digits, operators, and terms across generated multi-step math tokens—which is why Stage-3 pairs sampled evaluation with a deterministic `T=0.0, repetition_penalty=1.0` greedy baseline.
  2. Validate `ckpt["tokenizer_sha256"]` and `ckpt["model_config"]` in `train_model` when `init_from` is passed.
  3. Log a 50-step rolling mean train loss and `grad_scale` / overflow skips in `metrics.jsonl`.
  - **Affected test seams:** `tests/test_generation.py:69-83` (`test_repetition_penalty_discourages_prompt_tokens` must be updated to assert prompt tokens are **not** penalized under default `"generated"` scope while repeated generated tokens are penalized); `tests/test_sft_pipeline.py:205-222` (add `--init-from` mismatch rejection test).
- **Expected impact:** Restores accurate reuse of numbers, units, and prompt concepts in math/science answers; prevents silent `--init-from` mismatches and makes `fp16` training stability observable.
- **Verification test / pass criteria:** Updated `tests/test_generation.py` and `tests/test_sft_pipeline.py` pass; `--init-from` raises `ValueError` on mismatched `tokenizer_sha256`.

---

### Phase P3 — Evaluation Harness & Capability/Forgetting Gates

#### P3.1 — Per-Source Validation, GSM8K Exact-Match, Stage-1 Forgetting Gate & Batch-Size Parity
- **Evidence:**
  - `nexus/evaluation/evaluate.py:12-63` returns one scalar across `smoltalk` + `gsm8k` + leaked `stem_replay`; `cmd_train` uses `batch_size=32` (`36` batches) while `cmd_evaluate` defaults to `--batch-size 16` (`71` batches, `scripts/run_training.py:266`).
  - `cmd_evaluate` (`run_training.py:175-239`) never evaluates Stage-1 `stem_v3_main` validation shards (`val_loss=2.9604` baseline) or GSM8K `Final Answer:` accuracy.
- **Root cause or uncertainty:** Stage-2 reused Stage-1's single-scalar pretraining evaluator without task metrics, per-source breakdown, or batch-size consistency.
- **Severity:** **Critical**
- **Recommended fix:**
  1. Pass `--batch-size 32` in `notebooks/nexus_colab_training.ipynb:758-780` (or align `p_eval` default) and include `"num_examples"`, `"batch_size"`, and `"eval_precision": "fp32"` in `evaluate_model` output.
  2. Extend `cmd_evaluate` on SFT manifests to compute **per-source** `val_loss`/`perplexity` (`smoltalk`, `gsm8k`, `qa_only`) and select `best_val.pt` strictly on clean `qa_only` `val_loss`.
  3. Add optional `--stage1-manifest` / `--stage1-shards-dir` retention check (reporting `Δval_loss` vs `2.9604`) and a held-out `200`-example `openai/gsm8k` `test` `Final Answer:` exact-match scorer.
  - **Affected test seams:** `tests/test_sft_pipeline.py:224-245` (`eval_report.json` schema assertions) and `tests/test_colab_notebook.py` (if Colab Cell Group 10 CLI flags are checked).
- **Expected impact:** Eliminates `36` vs `71` batch confusion, prevents aggregate loss from masking math failures, and enforces a quantitative Stage-1 retention gate.
- **Verification test / pass criteria:** Stage-3 checkpoint pass criteria: (a) clean `qa_only` `val_loss` monotonically improves without `stem_replay` leakage; (b) Stage-1 `stem_v3_main` `val_loss` degradation `<= +0.15` nats vs `2.9604`; (c) non-zero improvement on held-out GSM8K exact-match over Stage-2 baseline.

---

#### P3.2 — Separate Prompt Suites, Dual Greedy/Sampled Decoding, `max_new_tokens=256` & EOS/Loop Telemetry
- **Evidence:**
  - `scripts/run_training.py:20-39, 213-216` mixes 6 Stage-1 incomplete prefixes with 10 SFT questions, uses `skip_special_tokens=True` (hiding EOS), logs only `distinct_2`, and Colab Cell Group 10 sets `EVAL_MAX_NEW=96`, `T=0.6`, `top_k=25`, `seed=42` with no greedy baseline.
- **Root cause or uncertainty:** Mixed prompt styles, 96-token truncation, and single-seed stochastic sampling blur model capability with decoding artifacts.
- **Severity:** **High**
- **Recommended fix:** Split `QUALITATIVE_PROMPTS` into `SFT_QA_PROMPTS` (formatted via `format_sft_prompt`) and `STAGE1_CONTINUATION_PROMPTS` (raw prefixes); raise `EVAL_MAX_NEW` to `192–256`; run deterministic greedy (`T=0.0, rep_penalty=1.0`) alongside sampled (`T=0.6`, distinct per-prompt seeds `seed + i`); log `stopped_on_eos`, `distinct_3`, and `repeat_4gram_rate`.
  - **Affected test seams:** `tests/test_sft_pipeline.py:245` (`assert len(report["qualitative_samples"]) == 16`) and `tests/test_colab_notebook.py:171` (`assert len(report["qualitative_samples"]) == len(QUALITATIVE_PROMPTS)`) must both be updated if suites are separated or structured into sub-lists.
- **Expected impact:** Cleanly measures instruction-following, stop-token reliability, and multi-step completion length without 96-token clipping.
- **Verification test / pass criteria:** Unit test verifies `stopped_on_eos` boolean accuracy and `repeat_4gram_rate` detection; Stage-3 greedy eval achieves `>= 85%` `stopped_on_eos` on `SFT_QA_PROMPTS` with zero unstopped suffix loops.

---

### Phase P4 — Capacity, Tokenization & Grounded-RAG Tradeoffs (`17.47M–20M` Bounds)

#### P4.1 — Evaluate Lightweight Local Grounded RAG vs. Tokenizer/Stage-1 Rebuild Within `17.47M–20M`
- **Evidence:**
  - `NEXUS-20M` has `17,465,088` total parameters (`14,195,712` core Transformer block params) and `vocab_size=8000` (`tokenizer_sha256=ae748482...`), with `NEXUS_MODEL_QUALITY_AUDIT.md:109-110, 118-127` establishing that `14.20M` core parameters cannot reliably memorize broad encyclopedic facts or complex multi-step arithmetic from parametric weights alone, and `notebooks/nexus_colab_training.ipynb:813` plans browser ONNX export (`~70 MB fp32 / ~18–22 MB int8`).
- **Root cause or uncertainty:** Parametric capacity (`14.20M` core) and `8k` prose BPE without digit splitting impose a physical ceiling even after clean SFT (`P1–P3`). Adding special tokens or changing `vocab_size` invalidates Stage-1's `best_val.pt` embedding table (`3,072,000` weights) unless Stage-1 is retrained or embeddings are resized+re-adapted.
- **Severity:** **High** (architectural realism tradeoff)
- **Recommended fix (Three Explicit Options for Owner Decision):**
  - **Option A (Recommended First — Zero Stage-1 Retrain, Preserves `17.47M` ONNX Size):** Keep `NEXUS-20M` (`17.47M`) and `ae748482...` frozen, run `P1 + P2 + P3` Stage-3 SFT (with `Question: ...\nAnswer:` + `" "` response prefix, or `\n` separator), and pair inference with a **lightweight local BM25/TF-IDF STEM passage retriever** (from verified OpenStax/STEM snippets, zero external LLM APIs) fed as `"Context: <snippet>\nQuestion: <q>\nAnswer:"` + `" <answer>"` (or `\n` separator, preserving the `ByteLevel` seam invariant with context-grounded SFT examples in Stage-3). *Directly addresses factual hallucination at `17.47M` scale.*
  - **Option B (Tokenizer Vocabulary Extension + Stage-3 SFT Adaptation):** Resize `token_embedding`/`lm_head` only to add `<|user|>`/`<|assistant|>` (`+2` rows = `+768` params, staying `17.47M`) while preserving Stage-1 weights; avoids Stage-1 retrain but still does not fix `8k` multi-digit tokenization or parametric fact storage.
  - **Option C (Full Stage-1 + Stage-2 Rebuild — Higher Compute Cost):** Retrain a `16k` BPE tokenizer with `\p{N}{1}` digit splitting (`~16k × 384 = 6.14M` embeddings, pushing total params near `~20.5M` unless `n_layers`/`d_model` stay `8/384`) and re-run ~4–7h Stage-1 pretraining on `~300M` tokens. **Defer unless `P1–P3 + Option A` proves insufficient.**
  - **Affected test seams:** Option A adds retrieval/context-formatting tests only (`tests/test_sft_pipeline.py`); Option B/C alter `tests/test_model_shapes.py` / `tests/test_tokenizer.py` parameter/vocab assertions.
- **Expected impact:** Option A provides the highest factual accuracy gain per compute hour within the `17.47M–20M` browser-ONNX budget without discarding Stage-1's `7,273s` T4 pretraining investment.
- **Verification test / pass criteria:** If Option A is chosen: hold-out STEM Q&A factual accuracy with retrieved context exceeds closed-book greedy accuracy on `SFT_QA_PROMPTS` while keeping total model size `= 17,465,088` parameters (`< 25 MB` quantized ONNX).

---

## 3. Project Owner Approval Gate

**Explicit Non-Modification Attestation:**  
At the conclusion of Stage-2.1, **zero production code, configs, notebooks, unit tests, tokenizers, datasets, or Stage-1/Stage-2 checkpoints have been edited or overwritten, and zero training runs have been executed.** Only the five read-only diagnostic/proposal Markdown reports exist as new untracked files (`DATASET_QUALITY_REPORT.md`, `SFT_PIPELINE_AUDIT.md`, `EVALUATION_AUDIT.md`, `STAGE2_DIAGNOSTIC_REPORT.md`, `IMPROVEMENT_PROPOSAL.md`).

**Implementation of Stage-3 awaits explicit Project Owner approval on the following decisions:**
1. **Approve P0 (Immediate, Zero-Retrain):** Run the read-only Colab/Drive diagnostic script (`P-D1..P-D6`) to resolve all Drive-gated metrics on `best_val.pt` and `sft_*.jsonl`.
2. **Approve P1 + P2 + P3 (Recommended Core Stage-3 SFT Fix):** Authorize updating `nexus/data/sft.py`, `nexus/evaluation/generate.py`, `nexus/evaluation/evaluate.py`, `nexus/training/train.py`, `scripts/run_training.py`, `notebooks/nexus_colab_training.ipynb`, and the locked test seams (`tests/test_sft_pipeline.py:29-32, 64-71, 245`, `tests/test_generation.py:69-83`, `tests/test_colab_notebook.py:171`) before launching a clean `~13`-minute Stage-3 SFT run from Stage-1 `best_val.pt`.
3. **Select P4 Path:** Choose **Option A** (keep `17.47M` + frozen `ae748482...` tokenizer + optional local BM25 OpenStax grounding), **Option B** (add `<|user|>`/`<|assistant|>` tokens), or **Option C** (full Stage-1 `16k` digit-split tokenizer + pretraining rebuild).
