# NEXUS-LLM Stage-2.1 Diagnostic Synthesis Report (`STAGE2_DIAGNOSTIC_REPORT.md`)

**Milestone:** Stage-2.1 Multi-Area Diagnostic Audit Synthesis (Areas 1–6)  
**Audited Run:** `nexus-20m-stem-sft` (`git_commit=8979781`, `status=approved_stage2_20m_sft`)  
**Companion Audits:** `DATASET_QUALITY_REPORT.md` (Areas 1 & 3), `SFT_PIPELINE_AUDIT.md` (Areas 2 & 5), `EVALUATION_AUDIT.md` (Area 4), `NEXUS_MODEL_QUALITY_AUDIT.md` (Stage-1 / 5M baseline context)  
**Integrity & Preservation Status:** **Read-only audit complete.** Zero edits made to `nexus/`, `tokenizer/`, `scripts/`, `configs/`, `notebooks/`, `tests/`, or `experiments/`; all existing `43/43` `pytest` tests pass untouched; zero training, fine-tuning, or dataset rebuilds started.

---

## 1. Executive Summary & Overarching Diagnosis

### Stage-2 Run Baseline (Verified Colab & Repository Telemetry)
- **Model & Initialization:** `NEXUS-20M` (`17,465,088` unique parameters: `3,072,000` weight-tied token/LM-head embeddings + `196,608` learned positional embeddings + `14,195,712` core Transformer blocks across 8 layers / 6 heads / `d_model=384` / `d_ff=1536` / `context_length=512` + `768` `ln_final`), initialized from Stage-1 `best_val.pt` (`/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt`, which trained `18,000` steps / `294,912,000` tokens to `val_loss=2.9604`, `ppl=19.30` in `experiments/logs/nexus_20m_stem_main_report.json`).
- **Training Configuration & Compute:** `2,000` steps (`batch_size=32`, `grad_accum=1`, `~2.99` epochs over `21,400` train examples = `668` batches/epoch, `64,000` example presentations), `lr=1.5e-4 -> 1.5e-5` (100-step warmup + cosine decay), `weight_decay=0.05`, `grad_clip=1.0`, `seed=42`, `Tesla T4` `torch.float16` (`peak_cuda_mb=6321.66`, `Measured tok/s=49736.1`, `elapsed_sec=779.018s`).
- **Dataset Mix (`22,527` kept = `21,400` train / `1,127` val, `val_fraction=0.05`):**
  - `smoltalk` (`smol-magpie-ultra`): `12,000` (`53.27%`)
  - `gsm8k` (`main`, `train`): `7,027` (`31.19%`, short of `target=7,500`)
  - `stem_replay` (`stem_v3_main_data/splits/train.jsonl`): `3,500` (`15.54%`)
- **Validation & Loss Telemetry:** `last_train_loss=1.6267282962799072` (single mini-batch at step 2000); `best_val_loss=1.8063816448679908` (`ppl=6.088377615701349`) in `cmd_train` (`num_batches=36`, `num_tokens=242,689`); `val_loss=1.80638163024442` (`ppl=6.088377526667529`) in `cmd_evaluate` (`num_batches=71`, `num_tokens=242,689`). Validation loss improved **monotonically** at every 250-step checkpoint: `[(250, 1.9649, 7.13), (500, 1.9104, 6.76), (750, 1.8761, 6.53), (1000, 1.8525, 6.38), (1250, 1.8329, 6.25), (1500, 1.8212, 6.18), (1750, 1.8125, 6.13), (2000, 1.8064, 6.09)]`.

### Overarching Diagnosis
Stage-2 SFT did **not** fail from optimizer divergence, broken causal masking, or an evaluation loss bug (`num_batches: 36` vs `71` is mathematically consistent). Instead, **five compounding codebase, data, evaluation, and capacity defects** explain why qualitative answers exhibit semantic repetition, topic drift, math errors, poor factuality, and weak instruction following while teacher-forced validation loss steadily fell:

1. **Train-vs-Inference Prompt Discontinuity & Seam Bug (`Critical`):** `SFTDataset` trains exclusively on `f"{q}\n\n"` (using bare `\n\n` that triggers an asymmetric `'ĊĊ'` vs `'Ċ', 'Ċ'` pre-tokenization split under `ByteLevel(add_prefix_space=False)`), whereas `cmd_evaluate` passes `QUALITATIVE_PROMPTS` raw **without `\n\n`** and mixes 6 Stage-1 incomplete prefixes with 10 questions. Teacher-forced `sft_val.jsonl` already supplies `\n\n`, masking this break completely.
2. **Corrupted `<|eos|>` Supervision (`Critical` / `High`):** `SFTDataset` hard-slices `(prompt_ids + resp_ids)[:513]`, silently **dropping `<|eos|>`** on long multi-step/explanatory answers, while `stem_replay` slices Stage-1 docs at `text[:1600]` mid-sentence with `prompt=""` and appends `<|eos|>`, teaching premature stops at arbitrary fragments and amplifying essay-continuation gradients.
3. **Validation Leakage & Blind Scalar Metric (`Critical`):** `notebooks/nexus_colab_training.ipynb:516` passes Stage-1 **`train.jsonl`** (already trained `~5.45` epochs) as `--replay-jsonl`, and `sft.py:194-208` leaks `~5%` (`~175` docs, `~100%` supervised tokens) into `sft_val.jsonl`. Single-scalar `val_loss` pools `smoltalk`, `gsm8k`, and leaked `stem_replay` without per-source loss, GSM8K exact-match, `<|eos|>` stopping rate, or Stage-1 forgetting checks.
4. **Sampling Distortion & `96`-Token Truncation (`High`):** `_apply_repetition_penalty` (`1.15`) penalizes all tokens in `idx_cond` **including prompt tokens**, actively suppressing reuse of digits, units, variables, and core question entities, while `EVAL_MAX_NEW=96` clips multi-step reasoning and single-seed stochastic decoding (`T=0.6`, `top_k=25`, `seed=42`) lacks a greedy `T=0.0` baseline.
5. **Unaligned Data Complexity & `14.20M`-Core Capacity Ceiling (`High`):** `53.27%` `smoltalk` is streamed unshuffled with permissive `None` metadata pass-throughs, fenced-code (` ``` `) exclusion, and college-level verbose prompts (calculus, survey CI, conditional probability), while `14.20M` core Transformer parameters (`8` layers, `d_model=384`) on an `8k` BPE without digit splitting or retrieval face a steep ceiling on multi-step `gsm8k` arithmetic and encyclopedic factuality.

### Epistemic Boundary: Verified Facts vs. Drive-Artifact-Gated Uncertainties

| Epistemic Class | Source Basis | Concrete Scope Covered |
| :--- | :--- | :--- |
| **(A) Code-, Probe- & Colab-Output-Verified Facts** | `D:\NEXUS-LLM` source, configs, tests (`43/43` pass), `nexus_20m_stem_main_report.json`, local read-only Python probes, and verbatim Stage-2 Colab output in `ORIGINAL_REQUEST.md:46-50` | Exact code paths (`sft.py`, `run_training.py`, `generate.py`, `evaluate.py`, `train.py`, `train_tokenizer.py`, `attention.py`, `notebook`); `NEXUS-20M` param breakdown (`14.20M` core); `SFTDataset` truncation/masking proofs; `ByteLevel` `\n\n` seam mismatch; `CausalSelfAttention` pad isolation (`0.00e+00`); repetition penalty prompt suppression; `36` vs `71` batch reconciliation; `215.34` supervised tok/ex (`42.06%` density); Stage-1 `train.jsonl` → `sft_val.jsonl` routing. |
| **(B) Drive-Artifact-Gated Uncertainties** | Artifacts absent locally and stored solely under `/content/drive/MyDrive/nexus-llm-runs/` (`stem_v3_sft_data/sft_{train,val}.jsonl`, `stem_v3_sft_manifest.json`, `stem_v3_main_tokenizer/tokenizer.json`, `nexus_20m_{main,sft}_run/checkpoints/best_val.pt`, `nexus_20m_sft_run/eval_report.json`, `metrics.jsonl`) | Exact per-source `val_loss` (`smoltalk` vs `gsm8k` vs `stem_replay`); exact `% > 513` EOS-dropped and `% > 497` prompt-truncated rows; exact `stem_replay` mid-sentence cutoff rate and token share; exact `smoltalk` `quality=None`/`category=None` and Magpie filler counts; `rejected["gsm8k"]` breakdown; `QUALITATIVE_PROMPTS` overlap with `sft_train/val`; full completion strings and `stopped_by_eos` rate across the 16 prompts; `GradScaler` scale history and Stage-1 `stem_v3_main` perplexity retention. |

---

## 2. Symptom-to-Root-Cause Matrix (All 5 Observed Stage-2 Symptoms)

Every symptom below is traced directly to verified NEXUS-LLM mechanisms (and bounded by explicit Drive probes where Drive artifacts are required for exact magnitudes):

| Observed Symptom | Primary Code / Data / Eval Root Causes in NEXUS-LLM | Contributing / Compounding Mechanisms | Drive-Gated Uncertainty to Quantify |
| :--- | :--- | :--- | :--- |
| **1. Semantic repetition** | **F2 (`sft.py:293`)**: `(prompt_ids + resp_ids)[:513]` silently drops `<|eos|>` on long examples, weakening stop-probability calibration.<br>**F9 (`generate.py:34-43, 88-90`)**: `_apply_repetition_penalty(1.15)` penalizes all tokens in `idx_cond` (including prompt tokens), forcing the sampler away from exact literal nouns/digits into repetitive paraphrase loops. | **F6 (`sft.py:191, 285`)**: `stem_replay` places `<|eos|>` at arbitrary `text[:1600]` cutoffs.<br>**F10/F12 (`run_training.py:42-46, 213, 215`)**: `skip_special_tokens=True` + `distinct_2`-only logging hide 3/4-gram/semantic loops and missed EOS.<br>*(Ruled out for Colab 16 prompts: `idx[:, -context_length:]` at `generate.py:86` never fired because total seq len `< 150 << 512`.)* | Exact `%` of `sft_train` examples `>513` tokens losing `<|eos|>` (Probe P-D2); exact `stopped_by_eos` vs `96`-cap hit rate in `eval_report.json` (Probe P-D6). |
| **2. Topic drift** | **F3 (`sft.py:91` vs `run_training.py:198`)**: `cmd_evaluate` omits SFT's `"\n\n"` prompt delimiter, leaving the model inside the masked prompt/Stage-1 continuation regime.<br>**F6 (`sft.py:191, 198`)**: `stem_replay` (`3,500` rows, `prompt=""`) supervises `~100%` of tokens (`~400–512`/doc vs shorter Q&A), exerting disproportionate essay-continuation gradient in `F.cross_entropy`. | **F7 (`train_tokenizer.py:52`)**: Bare `\n\n` merges as `'ĊĊ'` at end-of-prompt but splits as `'Ċ', 'Ċ'` before response text, and matches Stage-1 paragraph breaks (`clean.py:46`).<br>**F9 (`generate.py:88-90`)**: `1.15` penalty on prompt words (`"water"`, `"cycle"`, `"DNA"`, `"RAM"`) pushes generation off-topic.<br>**F10 (`run_training.py:22-27`)**: 6 of 16 prompts are Stage-1 sentence fragments. | Exact share of `sft_train` supervised tokens coming from `stem_replay` (Probe P-D2); completion shift when adding `"\n\n"` and setting `rep_penalty=1.0` (Probe P-D6). |
| **3. Incorrect mathematical answers** | **F11 (`model_nexus_20m.yaml`)**: `14.20M` core Transformer parameters (`8` layers, `d_model=384`) with no tool/calculator access have a tight capacity ceiling for multi-step `gsm8k` arithmetic (`31.19%` of corpus).<br>**F9 (`generate.py:34-43`)**: `_apply_repetition_penalty(1.15)` suppresses reuse of digits, operators, variables (`"x"`), and units (`"km"`, `"hour"`) already in `idx_cond`. | **F16 (`train_tokenizer.py:52`)**: `8k` `ByteLevel` BPE has no digit splitting (`\p{N}{1}`), fragmenting multi-digit numbers inconsistently.<br>**F10 (`notebook:712`)**: `EVAL_MAX_NEW=96` truncates multi-step derivations before `Final Answer:`.<br>**F8 (`sft.py:150`)**: Unshuffled `smoltalk` prefix skews toward advanced calculus/CI/probability (Sample docs 0–2) rather than elementary arithmetic. | Exact GSM8K `Final Answer:` exact-match accuracy at `T=0.0`, `rep_penalty=1.0`, `max_new_tokens=256` (Probe P-D6); `gsm8k` per-source `val_loss` and `>513` truncation rate (Probes P-D2, P-D6). |
| **4. Poor factual accuracy** | **F11 (`model_nexus_20m.yaml` & `NEXUS_MODEL_QUALITY_AUDIT.md`)**: `14.20M` core weights cannot reliably store broad encyclopedic facts without grounded retrieval (RAG).<br>**F8 (`sft.py:52-57, 89, 150`)**: Unshuffled `smoltalk` accepts `quality=None`/`category=None` rows, drops all ` ``` ` code-fenced CS answers (hurting `"algorithm"`/`"binary search"`), and over-represents verbose synthetic Magpie text. | **F9 (`generate.py:88-90`)**: Prompt-token penalty (`1.15`) suppresses exact domain terminology.<br>**F10 (`notebook:770-778`)**: Stochastic sampling (`T=0.6`, `top_k=25`) without a greedy `T=0.0` baseline amplifies small-model logit noise into factual hallucinations.<br>**F5 (`run_training.py:210-233`)**: Zero factual accuracy or Stage-1 retention gate. | Exact Stage-1 `stem_v3_main` `val_loss`/`ppl` drift after SFT (Probe P-D5); `smoltalk` `None`-metadata & filler fraction (Probe P-D3); greedy vs sampled factual quality (Probe P-D6). |
| **5. Weak instruction following despite falling `val_loss` (`1.9649 -> 1.8064`)** | **F1 (`notebook:516`, `sft.py:194-208`)**: ~`175` Stage-1 **`train.jsonl`** docs (`~100%` supervised) leaked into `sft_val.jsonl` (code-verified routing; exact `val_loss` downward bias magnitude gated on Probe P-D6).<br>**F3 (`sft.py:91` vs `run_training.py:198`)**: `sft_val.jsonl` includes `"\n\n"` in teacher-forced inputs, completely hiding the missing-`\n\n` inference bug in `cmd_evaluate`. | **F4 (`evaluate.py:12-63`)**: Single aggregate NLL pools `smoltalk` + `gsm8k` + leaked `stem_replay` and rewards high-frequency filler tokens over instruction compliance.<br>**F7 (`train_tokenizer.py:25`)**: Zero role tokens (`<\|user\|>`/`<\|assistant\|>`), unused `<\|bos\|>` (`id=2`), and ambiguous `\n\n` delimiter.<br>**F2 (`sft.py:293`)**: Missing `<\|eos\|>` targets on overlong rows (exact `smoltalk`/`gsm8k` `>513` drop rate gated on Probe P-D2; `stem_replay` mid-sentence `<\|eos\|>` is code-certain). | Per-source `val_loss` (`smoltalk` vs `gsm8k` vs `stem_replay` vs Q&A-only, Probe P-D6); prompt overlap between `QUALITATIVE_PROMPTS` and `sft_train`/`sft_val` (Probe P-D3). |

---

## 3. Consolidated Ranked Findings (Areas 1–6)

### Summary Ranking Table

| ID | Area(s) | Problem Summary | Severity | Cross-Ref (Milestone Audits) |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | Area 1 & 4 | Stage-1 `train.jsonl` → Stage-2 `sft_val.jsonl` validation leakage (`~175` memorized docs, `~100%` supervised tokens) | **Critical** | `DATASET_QUALITY` P1; `EVAL` 4.3 |
| **F2** | Area 2 | Silent `<|eos|>` removal (`>513`) & prompt right-truncation (`>497`) in `SFTDataset` | **Critical** | `SFT_PIPELINE` T1 |
| **F3** | Area 4 & 5 | Train-vs-inference prompt mismatch (`"\n\n"` omitted in `cmd_evaluate`) masked by teacher-forced `val_loss` | **Critical** | `SFT_PIPELINE` I1; `EVAL` 4.2 |
| **F4** | Area 4 | Single-scalar `val_loss` pools heterogeneous sources and leaked replay, masking math/factual failure | **Critical** | `EVAL` 4.3 |
| **F5** | Area 4 | Zero capability, GSM8K exact-match, Stage-1 forgetting, or EOS-stopping telemetry in `cmd_evaluate` | **Critical** | `EVAL` 4.4 |
| **F6** | Area 1 & 2 | `stem_replay` mid-sentence `text[:1600]` slicing, arbitrary `<|eos|>` supervision, gradient dilution (`prompt=""`), and manifest omission | **High** | `DATASET_QUALITY` P2; `SFT_PIPELINE` T2 |
| **F7** | Area 3 | Missing role/chat delimiters, unused `<|bos|>`, and verified `\n\n` concatenation seam mismatch under `ByteLevel(add_prefix_space=False)` | **High** | `DATASET_QUALITY` P3 |
| **F8** | Area 1 | `smoltalk` unshuffled sequential streaming, permissive `None` metadata pass-through, first-turn-only extraction, ` ``` ` exclusion & register mismatch | **High** | `DATASET_QUALITY` P4 |
| **F9** | Area 5 | `_apply_repetition_penalty` penalizes all prompt tokens (`1.15`), suppressing digits, units, variables, and key terms | **High** | `SFT_PIPELINE` I2 |
| **F10** | Area 4 & 5 | Flawed `QUALITATIVE_PROMPTS` suite (mixing 6 Stage-1 prefixes + 10 questions), `EVAL_MAX_NEW=96` cutoff, single-seed sampling, `distinct_2`-only metric | **High** | `SFT_PIPELINE` I3; `EVAL` 4.5 |
| **F11** | Area 2 | Unsmoothed `last_train_loss=1.6267`, `2.99`-epoch horizon without forgetting check, and `14.20M`-core capacity ceiling on math/factuality | **High** | `SFT_PIPELINE` T5 |
| **F12** | Area 5 | Fragile EOS-only stopping hidden by `skip_special_tokens=True` (with explicit confirmation that `512` context slide did not fire in eval) | **High** | `SFT_PIPELINE` I4 |
| **F13** | Area 4 | `num_batches: 36` vs `71` discrepancy (same `num_tokens: 242,689`), missing eval metadata, and silent `SFTDataset` skip count | **Medium** | `EVAL` 4.1 |
| **F14** | Area 1 | Exact-only deduplication (`ExactDeduplicator` allows same-prompt/different-answer split leakage) & zero eval/Stage-1-val decontamination | **Medium** | `DATASET_QUALITY` P5 |
| **F15** | Area 1 | `gsm8k` stream exhaustion shortfall (`7,027` vs `target=7,500`) under character heuristics | **Medium** | `DATASET_QUALITY` P6 |
| **F16** | Area 3 | `8k` `ByteLevel` BPE subword & multi-digit arithmetic fragmentation inside `512`-token context | **Medium** | `DATASET_QUALITY` P7 |
| **F17** | Area 2 | Per-batch mean NLL over `42.06%` active token density & `57.94%` masked padding compute (causal isolation verified clean) | **Medium** | `SFT_PIPELINE` T3 |
| **F18** | Area 2 | Unvalidated `--init-from` weight transfer (`tokenizer_sha256`/`model_config` unchecked) & `fp16` `GradScaler` telemetry gaps vs `fp32` eval/gen | **Medium** | `SFT_PIPELINE` T4 |

---

### Detailed Findings (Mandatory 6-Field Schema Across All Problems)

#### F1 — Stage-1 `train.jsonl` → Stage-2 `sft_val.jsonl` Validation Leakage
- **Evidence:**
  - *(Code-verified)* `notebooks/nexus_colab_training.ipynb:516, 594-595` sets `REPLAY_JSONL = RUNS_ROOT / "stem_v3_main_data" / "splits" / "train.jsonl"` and passes `--replay-jsonl` to `scripts/prepare_sft.py`. `nexus/data/sft.py:194-208` calls `assign_split(digest_hex, seed=seed, val_fraction=val_fraction)` (`0.05`) on `stem_replay` snippets and writes `split == "val"` rows to `sft_val.jsonl`.
  - *(Log-verified)* `experiments/logs/nexus_20m_stem_main_report.json:12, 21-22` confirms Stage-1 `train.jsonl` (`52,012` docs, `54,104,334` tokens) was already trained for `294,912,000 / 54,104,334 ≈ 5.45` epochs. At `3,500` replay rows (`ORIGINAL_REQUEST.md:47`), `~175` Stage-1 training snippets (`~15.5%` of `1,127` `sft_val` rows, `~100%` supervised tokens because `prompt=""`) enter `sft_val.jsonl`.
  - *(Drive-gated uncertainty)* Exact count and token share of leaked `stem_replay` rows inside `242,689` val tokens, and the exact magnitude by which those leaked rows lowered `val_loss` (`1.9649 -> 1.8064`), require reading `sft_val.jsonl` and running per-source evaluation on Drive (Probes P-D2, P-D3, P-D6).
- **Root cause or uncertainty:** `build_sft_corpus` (`sft.py:181-210`) applies the same random `assign_split` hash to `replay_jsonl` as unsplit external streams instead of isolating Stage-1 `train.jsonl` strictly to `sft_train.jsonl`. While the `~175`-row Stage-1 training leakage into `sft_val.jsonl` is code-verified, its exact quantitative contribution to the `1.9649 -> 1.8064` `val_loss` curve is magnitude-gated on Probe P-D6 (`val_loss[stem_replay]` vs `val_loss[qa_only]`).
- **Severity:** **Critical**
- **Recommended fix:** Route Stage-1 `train.jsonl` replay strictly to `sft_train.jsonl` only (`0` Stage-1 training docs in `sft_val.jsonl`). Source any replay validation strictly from Stage-1 `val.jsonl` or keep `sft_val.jsonl` pure Q&A.
- **Expected impact:** Removes `~175` memorized Stage-1 training documents from `sft_val.jsonl`, eliminating artificial downward bias on SFT validation loss.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` asserting `0` `--replay-jsonl` records appear in `sft_val.jsonl` and `find_leakage(stage1_train_texts, sft_val_texts) == 0`; run Probe P-D3 on Drive.

---

#### F2 — Silent `<|eos|>` Removal and Prompt Right-Truncation in `SFTDataset`
- **Evidence:**
  - *(Code-verified)* `nexus/data/sft.py:277-296` sets `span = context_length + 1 = 513`, `reserve_resp = min(16, max(2, span // 2)) = 16`, `max_prompt = 497`. Lines `290-291` right-truncate `prompt_ids = prompt_ids[:497]` (dropping the question end and `\n\n`); lines `285, 293` append `[eos_token_id]` to `resp_ids` and slice `full = (prompt_ids + resp_ids)[:513]`, silently stripping `<|eos|>` whenever `len(prompt_ids) + len(resp_ids) > 513` while retaining the sample.
  - *(Probe-verified)* Synthetic `SFTDataset` probe (`SFT_PIPELINE_AUDIT.md:46-48`) confirmed `len=505+20` yields `has_eos_in_target=False` with truncated prompt, `len=100+414` yields `has_eos_in_target=False`, and `len=100+413` yields `has_eos_in_target=True` at `targets[-1]`.
  - *(Drive-gated uncertainty)* Because `extract_qa_pair` caps `max_prompt_chars=400` and `max_response_chars=1400` (`sft.py:47-48`), the exact `%` of `smoltalk` and `gsm8k` rows exceeding `513` BPE tokens in `sft_train.jsonl`/`sft_val.jsonl` (versus `stem_replay` `text[:1600]`) is magnitude-gated on Drive `tokenizer.json` (Probe P-D2).
- **Root cause or uncertainty:** `SFTDataset` enforces `context_length=512` by blind Python slicing after appending `<|eos|>`, rather than token-budget curation or `<|eos|>` preservation. Note epistemic distinction: `stem_replay`'s arbitrary `text[:1600]` mid-sentence `<|eos|>` supervision (`F6`) is code-certain, whereas the exact `>513` EOS-drop rate on `smoltalk`/`gsm8k` under `400/1400` char caps is magnitude-gated on Probe P-D2.
- **Severity:** **Critical**
- **Recommended fix:** Filter/curate SFT examples by tokenized length (`len(prompt_ids) + len(resp_ids) <= span`) using the target tokenizer so `<|eos|>` is never silently dropped (and fail or warn explicitly if `SFTDataset` encounters overlong rows rather than stripping `<|eos|>`).
- **Expected impact:** Restores end-of-answer `<|eos|>` supervision on the longest reasoning/explanatory examples, curbing unstopped rambling and repetition.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` asserting every non-skipped `SFTDataset` sample preserves `eos_token_id` in `targets` (or drops overlong rows when `drop_truncated=True`); quantify exact current rate via Probe P-D2.

---

#### F3 — Train-vs-Inference Prompt Format Mismatch (`"\n\n"` Omitted) Masked by Teacher-Forced `val_loss`
- **Evidence:**
  - *(Code-verified)* `nexus/data/sft.py:91` formats every Q&A prompt as `f"{q}\n\n"` (asserted by `tests/test_sft_pipeline.py:29-32`). During validation (`sft.py:284-285, 304-305`), `SFTDataset` feeds `row["prompt"]` (including `"\n\n"`) in `input_ids` and masks `targets[:len(prompt_ids)-1] = -100`.
  - *(Code-verified)* `scripts/run_training.py:197-198` passes raw `QUALITATIVE_PROMPTS` directly to `tok.encode(prompt).ids` **without `"\n\n"`**, and `nexus/evaluation/generate.py:47-81` applies no SFT prompt wrapper.
  - *(Drive-gated uncertainty)* Exact completion delta between raw `prompt` and `f"{prompt}\n\n"` on `nexus_20m_sft_run/checkpoints/best_val.pt` requires Drive inference (Probe P-D6).
- **Root cause or uncertainty:** Validation is teacher-forced on pre-delimited `sft_val.jsonl` rows while inference feeds raw strings without the SFT question-to-answer boundary, so `val_loss` never exercises the broken inference prompt contract.
- **Severity:** **Critical**
- **Recommended fix:** Create a single shared `format_sft_prompt(question: str) -> str` helper (using explicit unambiguous role delimiters in Stage-3 that preserve the `ByteLevel(add_prefix_space=False)` concatenation seam: `prompt = f"Question: {q}\nAnswer:"` with `response = f" {a}"`, or `prompt = f"Question: {q}\nAnswer:\n"` with `response = a`) enforced identically in `sft.py`, `cmd_evaluate`, and all inference entry points.
- **Expected impact:** Immediately eliminates out-of-distribution prompt conditioning at inference time, stopping Stage-1-style prompt continuation and topic drift on questions.
- **Verification test:** Unit test verifying `cmd_evaluate` passes `format_sft_prompt(prompt)` to `tok.encode` matching `sft.py`; run Probe P-D6 A/B inference (`prompt` vs `f"{prompt}\n\n"`) on Drive.

---

#### F4 — Single-Scalar Aggregate `val_loss` Pools Heterogeneous Sources and Leaked Replay
- **Evidence:**
  - *(Code-verified + Log-verified)* `nexus/evaluation/evaluate.py:12-63` and `scripts/run_training.py:191` return a single token-weighted `val_loss` (`1.8064` over `242,689` tokens across `1,127` val examples = `215.34` tok/ex, `42.06%` density) ignoring `row["source"]`, pooling `53.27%` `smoltalk`, `31.19%` `gsm8k`, and `15.54%` leaked `stem_replay` (`prompt=""`, ~`400–512` supervised tokens/row).
  - *(Code-verified)* `sft.py:40` reduces GSM8K answers to `"\n\nFinal Answer: <ans>"` (a tiny fraction of tokens per sequence), so token-averaged NLL is dominated by conversational scaffolding and memorized Stage-1 prose.
  - *(Drive-gated uncertainty)* Exact per-source `val_loss` (`smoltalk` vs `gsm8k` vs `stem_replay`) and Q&A-only `val_loss` require probing `sft_val.jsonl` on Drive (Probe P-D6).
- **Root cause or uncertainty:** Pooling three distinct distributions (including memorized Stage-1 training documents) into one unweighted token NLL lets fluency gains on `smoltalk` and `stem_replay` mask stagnant arithmetic/factual competence.
- **Severity:** **Critical**
- **Recommended fix:** Report `val_loss`, `perplexity`, `num_tokens`, and `num_examples` **per source** (`smoltalk`, `gsm8k`, clean `stem_replay_val`, and aggregate Q&A-only excluding replay), plus `Final Answer:`-span NLL on `gsm8k`, and drive `best_val.pt` checkpoint selection solely on clean Q&A validation loss.
- **Expected impact:** Prevents leaked replay or verbose prose from masking math/QA regressions during training and checkpoint selection.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying per-source validation metrics sum exactly to aggregate `num_tokens`; run Probe P-D6 per-source `val_loss` on Drive.

---

#### F5 — Zero Generative Capability, Math Exact-Match, Stage-1 Forgetting, or EOS-Stopping Metrics
- **Evidence:**
  - *(Code-verified)* `scripts/run_training.py:210-233` logs only `val_loss`, `perplexity`, `num_tokens`, `num_batches`, and per-prompt `completion`, `generated_token_count`, `distinct_2`. Line `213` strips `<|eos|>` via `skip_special_tokens=True` with no `stopped_by_eos` flag.
  - *(Code-verified)* `cmd_evaluate` and `notebooks/nexus_colab_training.ipynb:705-806` never evaluate Stage-1 `stem_v3_main` validation shards (baseline `val_loss=2.9604`, `ppl=19.30` in `nexus_20m_stem_main_report.json:58-59`), never score GSM8K `Final Answer:` exact match, and never score factual accuracy/instruction adherence.
  - *(Drive-gated uncertainty)* Current Stage-2 GSM8K exact-match accuracy, Stage-1 perplexity drift, and `<|eos|>` stop rate require Drive Probes P-D5 and P-D6.
- **Root cause or uncertainty:** Stage-2 reused Stage-1's pretraining evaluation CLI (`cmd_evaluate`) without adding task-level generative benchmarks, stopping diagnostics, or retention gates.
- **Severity:** **Critical**
- **Recommended fix:** Add `stopped_by_eos` / `eos_rate` logging, a held-out `openai/gsm8k` (`test`) `Final Answer:` exact-match evaluator, a Stage-1 `stem_v3_main` validation retention check (`Δval_loss` / `Δppl`), and a structured 0–2 factual/instruction rubric for STEM Q&A.
- **Expected impact:** Replaces misleading fluency perplexity with falsifiable Stage-3 capability and non-regression acceptance gates.
- **Verification test:** Unit tests for `stopped_by_eos` reporting and GSM8K `Final Answer:` numeric parser (integers, negatives, decimals, commas); run Probes P-D5/P-D6 on Drive.

---

#### F6 — `stem_replay` Mid-Sentence `text[:1600]` Slicing, Arbitrary `<|eos|>` Targets, Gradient Dilution & Manifest Omission
- **Evidence:**
  - *(Code-verified)* `nexus/data/sft.py:191, 198` slices `normalize_text(text[:1600], strip_boilerplate=True)` without sentence-boundary snapping and sets `prompt=""`, `response=snippet`. `SFTDataset` (`sft.py:285, 304-308`) appends `[eos_token_id]` and leaves `targets[0..valid_len-2]` unmasked (`targets[0] = resp_ids[1]`, skipping `resp_ids[0]`, locked by `tests/test_sft_pipeline.py:68-71`).
  - *(Log-verified)* Stage-1 averages `~1,040` tokens/doc (`nexus_20m_stem_main_report.json:21-22`), so `text[:1600]` (`~350–512` tokens, `~100%` supervised) carries 2×–10× more supervised tokens per example than concise Q&A answers (`215.34` overall val average) inside `F.cross_entropy`.
  - *(Code-verified)* `build_sft_corpus` (`sft.py:216-240`) omits `stem_replay` from `manifest["sources"]` despite `counts["stem_replay"] == 3500`.
  - *(Drive-gated uncertainty)* Exact `%` of `stem_replay` rows ending mid-sentence, `% > 513` tokens, and exact supervised-token share in `sft_train.jsonl` require Probe P-D2.
- **Root cause or uncertainty:** `stem_replay` was bolted onto `SFTDataset` via raw character slicing and empty-prompt full-sequence `<|eos|>` supervision inside unweighted token cross-entropy, without manifest provenance.
- **Severity:** **High**
- **Recommended fix:** (1) Snap `stem_replay` snippets to complete sentence/paragraph boundaries (`<= 1200` chars / within token budget); (2) cap `stem_replay` to `<= 5–10%` of supervised tokens (e.g., `1,000–1,500` clean passages or down-weighted replay); (3) record `stem_replay` metadata in `manifest["sources"]`.
- **Expected impact:** Stops teaching premature `<|eos|>` after broken prose fragments, reduces unprompted textbook continuation drift, and fixes manifest provenance.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying sentence-terminal boundaries before `<|eos|>` on `stem_replay`, presence in `manifest["sources"]`, and replay token budget compliance.

---

#### F7 — Missing Role/Chat Delimiters, Unused `<|bos|>`, and Verified `\n\n` Pre-Tokenization Seam Mismatch
- **Evidence:**
  - *(Code-verified)* `tokenizer/train_tokenizer.py:25, 51-53` defines `SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]` (`0..3`) with `ByteLevelPreTokenizer(add_prefix_space=False)`, zero role tokens, and `<|bos|>` (`2`) unused in both Stage-1 (`shard.py:154`) and Stage-2 (`sft.py:284-285`).
  - *(Probe-verified)* In-memory `tokenizers` probe (`DATASET_QUALITY_REPORT.md:93-98`) shows that **when `'ĊĊ'` is a merged token in the BPE table**, `tok.encode("What is gravity?\n\n").ids + tok.encode("Gravity is a force.").ids` (`len=22`, ending in `'ĊĊ'`) **does not equal** `tok.encode("What is gravity?\n\nGravity is a force.").ids` (`len=23`, splitting `'Ċ', 'Ċ'` before `'G'`). Same mismatch confirmed on `"Solve for x: 2x + 5 = 15.\n\n"`. Crucially, because both `sft_train` and `sft_val` use `SFTDataset` separate encoding, this creates **Stage-1 prose vs. Stage-2 SFT boundary-token novelty** (bare `'ĊĊ'` is unseen before text in Stage-1 / joint encoding), rather than a train-vs-val split mismatch.
  - *(Code-verified)* Bare `\n\n` is identical to Stage-1 paragraph separators (`nexus/data/clean.py:46`).
  - *(Drive-gated uncertainty)* Confirm the `'ĊĊ'` merge precondition in Drive's `tokenizer.json` (`ae748482...`) via Probe P-D4.
- **Root cause or uncertainty:** Encoding `prompt` (`f"{q}\n\n"`) and `response` separately under GPT-2 `ByteLevel` regex (`\s+(?!\S)|\s+`) creates an asymmetric boundary token (`'ĊĊ'` vs `'Ċ', 'Ċ'`) on top of an ambiguous delimiter lacking role markers.
- **Severity:** **High**
- **Recommended fix:** Use explicit role delimiters compatible with the frozen Stage-1 vocabulary that pass `add_prefix_space=False` seam invariance—specifically `prompt = f"Question: {q}\nAnswer:"` paired with `response = f" {a}"` (or `prompt = f"Question: {q}\nAnswer:\n"` paired with `response = a`; avoid trailing space `"Answer: "` in `prompt` because `add_prefix_space=False` splits trailing space differently from space-prefixed response tokens)—and verify `tok.encode(prompt + response).ids == tok.encode(prompt).ids + tok.encode(response).ids`, updating `tests/test_sft_pipeline.py:29-32`.
- **Expected impact:** Eliminates the `\n\n` tokenizer boundary mismatch between SFT training, Stage-1 prose, and inference.
- **Verification test:** Tokenizer seam test in `tests/test_sft_pipeline.py` and `tests/test_tokenizer.py` asserting concatenated vs separate ID parity across representative Q&A pairs; run Probe P-D4 on Drive `tokenizer.json`.

---

#### F8 — `smoltalk` Unshuffled Sequential Prefix, Permissive `None` Pass-Through, Code (` ``` `) Exclusion & Complexity Mismatch
- **Evidence:**
  - *(Log-verified)* `smoltalk` (`smol-magpie-ultra`) is `12,000 / 22,527 = 53.27%` of the SFT corpus (`ORIGINAL_REQUEST.md:47`), and Sample docs 0–2 show advanced calculus, 1,000-employee survey confidence intervals, and conditional probability.
  - *(Code-verified)* `nexus/data/sft.py:150` scans sequentially (`raw_idx < target * 12 = 144,000`) with **zero shuffling**. Lines `52-57` reject `quality` / `category` only when `is not None`, passing `None` records silently. Lines `64-69` discard turns after the first `user -> assistant` pair, and line `89` drops any Q&A containing `"```"`, systematically removing code-backed CS/algorithm examples.
  - *(Drive-gated uncertainty)* Exact `smoltalk` category distribution, `quality is None`/`category is None` rate, and verbose Magpie filler (`"Sure..."`) rate require Probes P-D1 and P-D3 on Drive.
- **Root cause or uncertainty:** Sequential prefix streaming with permissive `None` guards and a blanket ` ``` ` rejection yields topic-skewed, verbose college-level synthetic prompts misaligned with `14.20M`-core capacity and elementary STEM Q&A.
- **Severity:** **High**
- **Recommended fix:** Strictly require non-`None` `quality in {"good", "very_good"}` and `category in _SFT_SMOLTALK_CATEGORIES`; add deterministic buffer shuffling; curate concise introductory/high-school STEM explanations; and preserve CS/algorithm explanations (stripping/reformatting fences or allowing short plain-text code steps instead of blanket ` ``` ` rejection).
- **Expected impact:** Removes sequential topic skew and `None`-metadata leakage, restores CS/algorithm coverage, and aligns answer register with `NEXUS-20M`'s capacity.
- **Verification test:** Unit tests in `tests/test_sft_pipeline.py` verifying `extract_qa_pair` rejects `quality=None`/`category=None` and verifying shuffled vs unshuffled stream coverage; run Probe P-D3 on Drive.

---

#### F9 — `_apply_repetition_penalty` (`1.15`) Penalizes Prompt Tokens, Suppressing Numbers, Units, and Key Terms
- **Evidence:**
  - *(Code-verified)* `nexus/evaluation/generate.py:34-43, 88-90` passes full `idx_cond` (prompt + generated tokens) into `_apply_repetition_penalty`, scaling logits of all `torch.unique(seen_ids)` by `/ 1.15` (if `>0`) or `* 1.15` (if `<0`). Colab Cell Group 10 (`notebooks/nexus_colab_training.ipynb:776-777`) runs `repetition_penalty=1.15`. `tests/test_generation.py:69-83` explicitly asserts prompt-token penalization.
  - *(Probe-verified)* Synthetic probe (`SFT_PIPELINE_AUDIT.md:251`) confirmed `logits=[[5.0, 4.5, -2.0, 3.0]]` with prompt `seen_ids=[[0, 2, 0]]` flips argmax from `0` (`5.0 -> 4.3478`) to `1` (`4.5`) before generating a single token.
  - *(Drive-gated uncertainty)* Exact completion differences on the 16 prompts under `repetition_penalty=1.0` vs `1.15` require Probe P-D6 on Drive.
- **Root cause or uncertainty:** Penalizing prompt tokens inside `idx_cond` directly suppresses legitimate reuse of question nouns (`"water"`, `"DNA"`, `"RAM"`, `"binary"`), units (`"km"`, `"hour"`), variables (`"x"`), and digits (`"2"`, `"5"`, `"1"`, `"6"`, `"0"`), forcing paraphrase drift and arithmetic mistakes.
- **Severity:** **High**
- **Recommended fix:** Restrict repetition penalty to **generated tokens only** (`idx_cond[:, prompt_len:]`, optionally over a recent window or mild `1.05–1.10`) and run `repetition_penalty=1.0` as the greedy baseline. Update `tests/test_generation.py:69-83` alongside the Stage-3 change.
- **Expected impact:** Restores accurate reuse of prompt entities, units, variables, and multi-digit intermediate numbers.
- **Verification test:** Update `tests/test_generation.py` to test generated-only repetition penalty (verifying prompt tokens remain unpenalized); run Probe P-D6 comparing `1.0` vs `1.15` at `T=0.0` on Drive.

---

#### F10 — Flawed `QUALITATIVE_PROMPTS` Suite, Truncating `EVAL_MAX_NEW=96`, Single-Seed Sampling & `distinct_2`-Only Metric
- **Evidence:**
  - *(Code-verified)* `scripts/run_training.py:20-39` mixes 6 Stage-1 incomplete sentence prefixes (lines `22-27`) with 10 SFT questions/imperatives (lines `29-38`).
  - *(Code-verified)* `notebooks/nexus_colab_training.ipynb:712, 770-778` sets `EVAL_MAX_NEW=96` (CLI default `48`, `run_training.py:268`) and evaluates only `temperature=0.6, top_k=25, repetition_penalty=1.15, seed=42` (reusing `seed=42` on every prompt in `run_training.py:197-209`) with zero greedy `temperature=0.0` baseline.
  - *(Code-verified)* `run_training.py:42-46, 215` computes only `distinct_2`, missing 3/4-gram phrase loops and semantic repetition.
  - *(Drive-gated uncertainty)* Exact rate of `generated_token_count == 96` truncation in Colab's `eval_report.json` requires Probe P-D6.
- **Root cause or uncertainty:** Conflating Stage-1 prefix-completion probes with unformatted SFT questions, clipping multi-step responses at 96 tokens, and omitting a deterministic greedy decode confound sampling noise and truncation with model capability.
- **Severity:** **High**
- **Recommended fix:** Separate prompts into an SFT Q&A/Reasoning Suite (formatted via `format_sft_prompt` and decontaminated) and a Stage-1 Continuation Retention Suite; raise `max_new_tokens` to `192–256`; run paired greedy (`T=0.0, rep_penalty=1.0`) + multi-seed sampled decoding (`seed + i`); log `distinct_3` and `repeat_4gram_rate`.
- **Expected impact:** Isolates true model knowledge from sampling noise and prevents 96-token cutoff on multi-step solutions.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` / `tests/test_generation.py` verifying dual-mode eval output structure and `repeat_4gram_rate` detector on synthetic looped sequences.

---

#### F11 — Unsmoothed `last_train_loss`, `2.99`-Epoch Horizon Without Forgetting Check, and `14.20M`-Core Capacity Ceiling
- **Evidence:**
  - *(Code-verified + Log-verified)* `21,400 // 32 = 668` batches/epoch (`drop_last=True`, `run_training.py:147`), so `max_steps=2000` (`training_20m_sft.yaml:8`) = `2.994` epochs (`64,000` example presentations). `train.py:188` records `last_train_loss=1.6267` from only the single final mini-batch at step 2000. Meanwhile `val_loss` fell monotonically `1.9649 -> 1.8064`.
  - *(Probe-verified)* `NEXUS-20M` (`17,465,088` total params) has `3,268,608` embedding params and only `14,195,712` (`14.20M`) Transformer block params (`SFT_PIPELINE_AUDIT.md:184-188`).
  - *(Drive-gated uncertainty)* Full `metrics.jsonl` train curve (`50..2000`) and Stage-1 `stem_v3_main` val perplexity drift on `best_val.pt` require Probe P-D5 on Drive.
- **Root cause or uncertainty:** Optimization did not diverge (`val_loss` dropped monotonically), and `1.6267` vs `1.8064` reflects single-batch variance rather than overfitting; however, missing rolling-loss/forgetting telemetry obscures Stage-1 retention, and `14.20M` core blocks impose a genuine capacity ceiling on multi-step GSM8K reasoning and encyclopedic recall.
- **Severity:** **High**
- **Recommended fix:** Log rolling 50-step mean train loss in `train.py`, track Stage-1 `stem_v3_main` val perplexity before/after SFT, and calibrate Stage-3 SFT complexity (1–2 step math and concise grounded Q&A) or pair with local retrieval rather than expecting multi-step GSM8K memorization from `14.20M` core weights.
- **Expected impact:** Accurate training/forgetting observability and realistic task alignment for `17.47M` capacity.
- **Verification test:** Run Probe P-D5 on Drive (`metrics.jsonl` rolling mean + Stage-1 `val_loss` vs `2.9604`).

---

#### F12 — Fragile EOS-Only Stopping Hidden by `skip_special_tokens=True` (Context Slide Ruled Out in Eval)
- **Evidence:**
  - *(Code-verified)* `nexus/evaluation/generate.py:107-108` stops only on `token_id == eos_token_id` or `max_new_tokens`. `scripts/run_training.py:213` calls `tok.decode(gen_ids, skip_special_tokens=True)`, discarding `<|eos|>` without recording `stopped_by_eos`.
  - *(Boundary proof)* All 16 `QUALITATIVE_PROMPTS` (`run_training.py:22-38`) are `3–17` words (`<= ~30` tokens) and `EVAL_MAX_NEW=96` (`notebook:712`), so total sequence length never exceeded `~130 << 512` (`context_length`). Thus `idx[:, -context_length:]` (`generate.py:86`) **did NOT trigger** during the 16-prompt Colab evaluation (though it would drop prompt tokens in interactive sessions `>512` tokens, shifting learned `position_embedding` indices in `embeddings.py:40-43`).
  - *(Drive-gated uncertainty)* Exact `<|eos|>` hit rate across the 16 Colab prompts requires inspecting `eval_report.json` / re-running with `skip_special_tokens=False` (Probe P-D6).
- **Root cause or uncertainty:** Bidirectional corruption of `<|eos|>` calibration (dropped on `>513` rows in F2, forced mid-sentence on `stem_replay` in F6) leaves stopping unreliable, while `skip_special_tokens=True` makes EOS failure invisible in `eval_report.json`.
- **Severity:** **High**
- **Recommended fix:** Fix `<|eos|>` supervision (F2 & F6), record `stopped_by_eos` explicitly in `cmd_evaluate`, and add an optional n-gram repeat guard strictly as a diagnostic/inference safeguard (never masking broken EOS training).
- **Expected impact:** Makes EOS stopping observable and restores clean end-of-answer termination.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying `stopped_by_eos` accuracy in `cmd_evaluate`; inspect Drive `eval_report.json` via Probe P-D6.

---

#### F13 — Evaluation `num_batches: 36` vs `71` Discrepancy (Identical `num_tokens: 242,689`), Missing Metadata & Silent `SFTDataset` Skips
- **Evidence:**
  - *(Log-verified + Code-verified)* `cmd_train` (`ORIGINAL_REQUEST.md:48`, `run_training.py:150`, `training_20m_sft.yaml:6`) uses `batch_size=32` (`ceil(1127 / 32) = 36`), whereas `cmd_evaluate` (`ORIGINAL_REQUEST.md:50`, `run_training.py:190, 266`, `notebook:758-781`) defaults to `--batch-size 16` (`ceil(1127 / 16) = 71`). Both compute `evaluate_model` (`evaluate.py:38-44, 57`) in `fp32` with `drop_last=False` and `max_batches=None`, giving identical `num_tokens=242,689` and `val_loss` differing by `1.462e-8`.
  - *(Code-verified)* `SFTDataset.__init__` (`sft.py:295-296`) silently skips rows with `valid_len <= len(prompt_ids) + 1` without logging a count, and `evaluate_model` omits `num_examples`, `batch_size`, and `eval_precision`.
  - *(Drive-gated uncertainty)* Confirm `len(SFTDataset(val_jsonl)) == 1127` (`0` skipped) via Probe P-D2.
- **Root cause or uncertainty:** Benign `batch_size=32` vs `16` default difference plus token-weighted NLL invariance (`1.462e-8` FP32 reduction noise), compounded by undocumented report metadata.
- **Severity:** **Medium**
- **Recommended fix:** Pass `--batch-size 32` in Colab Cell Group 10 (or align `cmd_evaluate` default), log `num_examples`, `batch_size`, and `eval_precision` in `evaluate_model` / `eval_report.json`, and record `skipped_short_examples` in `SFTDataset`.
- **Expected impact:** Eliminates `num_batches` audit confusion and silent dataset shrinkage.
- **Verification test:** Unit test verifying `batch_size=32` (`36` batches) vs `batch_size=16` (`71` batches) on `N=1127` produce identical `num_tokens`, `<1e-6` `val_loss` delta, and `num_examples` metadata.

---

#### F14 — Exact-Only Deduplication & Zero `QUALITATIVE_PROMPTS` / Stage-1-Val Decontamination
- **Evidence:**
  - *(Code-verified + Probe-verified)* `nexus/data/deduplicate.py:10-30` and `sft.py:124, 157-161` hash `f"{prompt}{response}"`. Local `ExactDeduplicator` probe (`DATASET_QUALITY_REPORT.md:131`) confirmed identical `prompt` with distinct `response` returns `is_duplicate == False` and can split across `sft_train` and `sft_val`.
  - *(Code-verified)* `sft.py` performs zero overlap check against `QUALITATIVE_PROMPTS` (`run_training.py:20-39` — note `"What is the Pythagorean theorem?"` also appears in `tests/test_sft_pipeline.py:21`) or Stage-1 `val.jsonl`.
  - *(Drive-gated uncertainty)* Exact prompt-collision and `QUALITATIVE_PROMPTS` overlap rates in `sft_train`/`sft_val` require Probe P-D3.
- **Root cause or uncertainty:** Stage-1 document-level deduplication/splitting was reused without prompt-level split grouping (`assign_split` on `prompt`), near-duplicate filtering, or held-out eval decontamination.
- **Severity:** **Medium**
- **Recommended fix:** Group `assign_split` by normalized `prompt` digest for Q&A pairs, add prompt-stem/n-gram near-duplicate filtering, and enforce an explicit decontamination blocklist covering all eval prompts and Stage-1 `val.jsonl`.
- **Expected impact:** Eliminates same-prompt train/val leakage and benchmark memorization.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying same-prompt/different-answer pairs receive identical `assign_split` and eval prompts are excluded.

---

#### F15 — `gsm8k` Stream Exhaustion Shortfall (`7,027` vs `target=7,500`)
- **Evidence:**
  - *(Log-verified)* Colab output (`ORIGINAL_REQUEST.md:47`) shows `Streaming SFT source=gsm8k (target=7500)...` -> `counts={'smoltalk': 12000, 'gsm8k': 7027, 'stem_replay': 3500}` (`473` short of target; `openai/gsm8k` `train` has `7,473` total rows, so `~446` were dropped by `extract_qa_pair` / dedup).
  - *(Drive-gated uncertainty)* Exact `rejected["gsm8k"]` vs `duplicates_dropped` counts reside in `stem_v3_sft_manifest.json` on Drive (Probe P-D1).
- **Root cause or uncertainty:** `prepare_sft.py:17` sets `--gsm8k-target 7500` above the source split size (`7,473`), and character bounds (`max_prompt_chars=400`, `max_response_chars=1400`) filter `~446` rows silently without logging a shortfall warning.
- **Severity:** **Medium**
- **Recommended fix:** Align `gsm8k_target` with available clean rows (log a warning if `kept < target`), replace character heuristics with token-budget checks (`<= 512`), and supplement with simpler 1–2 step arithmetic Q&A if desired.
- **Expected impact:** Prevents silent dataset shortfalls and avoids dropping valid multi-step GSM8K examples that fit within 512 tokens.
- **Verification test:** Inspect `rejected` in Probe P-D1; add shortfall warning test in `tests/test_sft_pipeline.py`.

---

#### F16 — `8k` ByteLevel BPE Subword & Multi-Digit Number Fragmentation
- **Evidence:**
  - *(Code-verified + Probe-verified)* `tokenizer/train_tokenizer.py:40, 52` trains an `8,000`-vocab `ByteLevel` BPE (`add_prefix_space=False`, `tokenizer_sha256=ae748482...`). In-memory probe (`DATASET_QUALITY_REPORT.md:160`) shows contiguous digits remain single pre-tokens (`'12345'`, `'67890'`), splitting uncommon numbers inconsistently and expanding STEM/math text against the `512`-token ceiling.
  - *(Drive-gated uncertainty)* Actual `sft_train.jsonl` token-length percentiles (`p50/p95/p99/max`) and multi-digit GSM8K splits under Drive `tokenizer.json` require Probes P-D2 and P-D4.
- **Root cause or uncertainty:** Reusing Stage-1's compact `8k` prose BPE without digit splitting (`\p{N}{1}`) forces arithmetic to learn inconsistent multi-digit merges and increases `>513` truncation risk.
- **Severity:** **Medium**
- **Recommended fix:** Keep `ae748482...` frozen for Stage-2.x compatibility (to preserve Stage-1 embeddings) while curating SFT records strictly by token count (`<= 512`), and evaluate digit-split pre-tokenization + `16k` vocab only if a Stage-1 tokenizer rebuild is approved in P4.
- **Expected impact:** Eliminates BPE-expansion EOS truncation immediately without invalidating Stage-1 weights.
- **Verification test:** Run Probe P-D4 on Drive `tokenizer.json`; assert `0` kept SFT records exceed `context_length + 1` tokens.

---

#### F17 — Per-Batch Mean NLL Over `42.06%` Active Token Density & Unmasked Padding Compute
- **Evidence:**
  - *(Code-verified + Log-verified)* `NexusTransformer.forward` (`transformer.py:109-113`) averages `F.cross_entropy(..., ignore_index=-100)` per micro-batch (`N_valid`). `CausalSelfAttention` (`attention.py:32-37, 59-60`) uses causal `tril` without a key-padding mask. Val density is `242,689 / (1,127 * 512) = 42.06%` (`57.94%` masked `prompt` + `pad`).
  - *(Probe-verified)* `PADDING_MASK_PROBE` (`SFT_PIPELINE_AUDIT.md:120-123`) confirmed `valid_pos_diff = 0.00e+00` (zero mathematical leakage from trailing pads into valid logits), while pad positions compute unused hidden states (`pad_pos_diff = 1.2845`) ignored in loss.
  - *(Drive-gated uncertainty)* Exact per-source supervised token proportions in `sft_train.jsonl` require Probe P-D2.
- **Root cause or uncertainty:** Batch-level `mean` NLL gives long `stem_replay` rows (`~400–512` valid tokens) 4×–10× more gradient weight than short Q&A answers while wasting `~58%` of forward FLOPs on masked positions.
- **Severity:** **Medium**
- **Recommended fix:** Cap/down-weight `stem_replay` token share (`<=5–10%`) and consider dynamic batch padding to `max_len_in_batch` (or packed sequences with block-diagonal causal masks) in Stage-3.
- **Expected impact:** Balances Q&A vs replay gradients and cuts wasted pad FLOPs by `~40–55%`.
- **Verification test:** Quantify per-source supervised tokens via Probe P-D2; verify loss parity (`<1e-5` difference on unpadded tokens) if dynamic batch padding is introduced.

---

#### F18 — Unvalidated `--init-from` Weight Transfer & `fp16` `GradScaler` Telemetry Gaps
- **Evidence:**
  - *(Code-verified)* `train.py:117-118` -> `checkpoint.py:113-133` loads `model_state_dict` on `--init-from` without checking `ckpt["tokenizer_sha256"]` or `ckpt["model_config"]`. `train.py:98-99, 153-181` trains with `fp16` `autocast` + `GradScaler` without logging `grad_scale` or skipped steps to `metrics.jsonl`, while `evaluate_model` (`evaluate.py:34`) and `generate_tokens` (`generate.py:87`) run in `fp32`.
  - *(Log-verified)* `tokenizer_sha256` (`ae748482...`) and `parameter_count` (`17,465,088`) match Stage-1 in Colab output (`ORIGINAL_REQUEST.md:48`), but `scaler_state_dict` in `best_val.pt` resides on Drive.
- **Root cause or uncertainty:** Missing defensive init guards and `GradScaler` logging; `fp16` overflow/step-skip rate cannot be verified locally without reading `best_val.pt` on Drive (Probe P-D5).
- **Severity:** **Medium**
- **Recommended fix:** Validate `tokenizer_sha256` and `model_config` inside `train_model` when `init_from` is supplied, and log `grad_scale` / overflow skips in `metrics.jsonl`.
- **Expected impact:** Prevents silent cross-tokenizer/config weight corruption and makes `fp16` numerical stability observable.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying `--init-from` raises `ValueError` on mismatched `tokenizer_sha256`; inspect `scaler_state_dict["scale"]` via Probe P-D5.

---

### Area 6 Independent Review Summary
Independent cross-verification against `D:\NEXUS-LLM` source (`HEAD` `8979781`), `ORIGINAL_REQUEST.md`, and `43/43` passing `pytest` tests confirms:
1. All code citations, arithmetic (`22,527` total, `53.27%`/`31.19%`/`15.54%`, `215.34` val tokens/ex, `42.06%` active density, `2.994` epochs, `14.20M` core params), and synthetic probes (`SFTDataset` truncation/masking, `ByteLevel` `\n\n` seam, `CausalSelfAttention` pad isolation, `_apply_repetition_penalty` prompt flip, `36` vs `71` batch-invariance) are reproducible and grounded.
2. Context-window wraparound (`generate.py:86`) is explicitly **ruled out** as a cause of the 16 Colab prompt failures (`<150 << 512`).
3. No unverified Drive-only distribution or unprinted completion string is asserted as fact; all Drive-gated items are isolated below in Section 5.

---

## 4. Reconciliation of `num_batches: 36` vs `71` (`num_tokens: 242,689`)

| Attribute | Training-Loop Validation (`cmd_train` at step 2000) | Standalone Evaluation (`cmd_evaluate` on `best_val.pt`) | Reconciliation |
| :--- | :--- | :--- | :--- |
| **Invocation & Config** | `scripts/run_training.py:150` (`val_loader`) using `configs/training_20m_sft.yaml:6` | `scripts/run_training.py:190, 266` (`p_eval` default `--batch-size 16`, omitted by `notebooks/nexus_colab_training.ipynb:758-781`) | Intentional default mismatch (`32` vs `16`) |
| **Batch Size / `drop_last`** | `batch_size = 32`, `drop_last = False` | `batch_size = 16`, `drop_last = False` | All `1,127` val rows evaluated in both |
| **`num_batches`** | **`36`** (`35 × 32 + 7 = 1,127`) | **`71`** (`70 × 16 + 7 = 1,127`) | `ceil(1127 / 32) = 36` vs `ceil(1127 / 16) = 71` |
| **`num_tokens`** | **`242,689`** | **`242,689`** | Exact match (`0` delta; `max_batches=None` in both) |
| **Precision (`autocast`)** | `fp32` (`evaluate_model` at `train.py:214` is outside `autocast`) | `fp32` (`evaluate_model` at `run_training.py:191`) | Both run `fp32`; `1.462e-8` delta is CUDA FP32 reduction order |
| **`val_loss` / `perplexity`** | `1.8063816448679908` / `6.088377615701349` | `1.80638163024442` / `6.088377526667529` | Exact token-weighted NLL (`total_nll / total_tokens`, `evaluate.py:42-57`) |

Confirmed independently by both our local synthetic probe (`bs=32 -> 36 batches`, `bs=16 -> 71 batches`, `num_tokens=7,871`, `diff=3.677e-8`) and Stage-1 `nexus_20m_stem_main_report.json:14, 58-62` (`diff=1.207e-8` across `5,372` val windows, `num_batches=336` at `bs=16`).

---

## 5. Consolidated Read-Only Colab / Google Drive Probe Checklist

Run the following **strictly non-destructive, read-only** diagnostic script in Colab after mounting Google Drive (`/content/drive/MyDrive/nexus-llm-runs/`). It modifies zero files and resolves every Drive-artifact-gated uncertainty (`P-D1` through `P-D6`):

```python
import json, re
from collections import Counter
from pathlib import Path
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Subset

from nexus.config import load_model_config
from nexus.data.dataset import ShardedTokenDataset
from nexus.data.deduplicate import text_digest
from nexus.data.sft import SFTDataset
from nexus.evaluation.evaluate import evaluate_model
from nexus.evaluation.generate import generate_tokens
from nexus.model.transformer import NexusTransformer
from nexus.training.checkpoint import load_checkpoint
from scripts.run_training import QUALITATIVE_PROMPTS

ROOT = Path("/content/drive/MyDrive/nexus-llm-runs")
SFT_DIR = ROOT / "stem_v3_sft_data"
MANIFEST = json.loads((ROOT / "stem_v3_sft_manifest.json").read_text(encoding="utf-8"))
TOK_PATH = ROOT / "stem_v3_main_tokenizer" / "tokenizer.json"
TOK = Tokenizer.from_file(str(TOK_PATH))
EOS_ID = TOK.token_to_id("<|eos|>")
PAD_ID = TOK.token_to_id("<|pad|>") or 0
CTX = 512

def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

train_rows = load_jsonl(SFT_DIR / "sft_train.jsonl")
val_rows = load_jsonl(SFT_DIR / "sft_val.jsonl")

# P-D1: Manifest provenance, rejections & duplicates
print("[P-D1] counts:", MANIFEST.get("counts"), "rejected:", MANIFEST.get("rejected"), "dups_dropped:", MANIFEST.get("duplicates_dropped"))
print("[P-D1] sources:", [s.get("dataset_name") for s in MANIFEST.get("sources", [])])

# P-D2: Exact per-source token budgets, >497 prompt truncations, >513 silent EOS drops, & stem_replay mid-cuts
for split_name, rows, path in [("sft_train", train_rows, SFT_DIR / "sft_train.jsonl"), ("sft_val", val_rows, SFT_DIR / "sft_val.jsonl")]:
    src_counts = Counter(r.get("source", "unknown") for r in rows)
    sup_toks, gt497, gt513_no_eos, replay_mid_cut = Counter(), Counter(), Counter(), 0
    for r in rows:
        src = r.get("source", "unknown")
        lp = len(TOK.encode(r.get("prompt", "")).ids)
        lr = len(TOK.encode(r["response"]).ids) + 1
        eff_p = min(lp, 497)
        sup_toks[src] += max(0, min(eff_p + lr, CTX + 1) - max(0, eff_p - 1) - 1)
        if lp > 497: gt497[src] += 1
        if eff_p + lr > CTX + 1: gt513_no_eos[src] += 1
        if src == "stem_replay" and not r["response"].rstrip().endswith((".", "!", "?", '"', ")")):
            replay_mid_cut += 1
    ds = SFTDataset(path, lambda t: TOK.encode(t).ids, CTX, EOS_ID, PAD_ID)
    print(f"[P-D2] {split_name}: jsonl={len(rows)}, SFTDataset_kept={len(ds)}, counts={dict(src_counts)}")
    print(f"       sup_toks={dict(sup_toks)}, >497_prompt={dict(gt497)}, >513_eos_dropped={dict(gt513_no_eos)}, replay_mid_cut={replay_mid_cut}")

# P-D3: Stage-1 train->val leakage, smoltalk filler, same-prompt collisions & QUALITATIVE_PROMPTS overlap
s1_train_digests = {text_digest(r["text"][:1600]) for r in load_jsonl(ROOT / "stem_v3_main_data/splits/train.jsonl")}
val_replay = [r for r in val_rows if r.get("source") == "stem_replay"]
print("[P-D3] sft_val stem_replay:", len(val_replay), "matches in s1_train[:1600]:", sum(1 for r in val_replay if text_digest(r["response"]) in s1_train_digests))

filler_re = re.compile(r"^(sure|certainly|of course|great question|here('s| is))", re.I)
smol_train = [r for r in train_rows if r.get("source") == "smoltalk"]
print("[P-D3] smoltalk Magpie filler starts:", sum(1 for r in smol_train if filler_re.match(r["response"])), "/", len(smol_train))

train_p = {text_digest(r["prompt"]) for r in train_rows if r.get("prompt")}
print("[P-D3] same-prompt sft_train/sft_val collisions:", sum(1 for r in val_rows if r.get("prompt") and text_digest(r["prompt"]) in train_p))
# Restrict leakage check to prompt text (matching short phrases like "the water cycle" in prose responses triggers false positives).
all_prompts = [r.get("prompt", "").lower() for r in train_rows + val_rows if r.get("prompt")]
print("[P-D3] QUALITATIVE_PROMPTS prompt-only substring hits:", {qp: sum(1 for p in all_prompts if qp.lower().rstrip(".?!") in p) for qp in QUALITATIVE_PROMPTS})

# P-D4: Drive tokenizer.json '\n\n' seam & multi-digit number tokenization
print("[P-D4] 'ĊĊ' id:", TOK.token_to_id("ĊĊ"))
p_test, r_test = "Solve for x: 2x + 5 = 15.\n\n", "Subtract 5 from both sides."
print("[P-D4] seam exact eq?:", TOK.encode(p_test).ids + TOK.encode(r_test).ids == TOK.encode(p_test + r_test).ids)
for num in ["12", "18", "60", "2.5", "150", "12345", "67890"]:
    print(f"[P-D4] {num!r} -> {TOK.encode(num).tokens}")

# P-D5: Checkpoint integrity, GradScaler health, smoothed train loss & Stage-1 forgetting check
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_cfg = load_model_config("configs/model_nexus_20m.yaml")
model = NexusTransformer(model_cfg).to(device)
ckpt_path = ROOT / "nexus_20m_sft_run/checkpoints/best_val.pt"
ckpt = load_checkpoint(ckpt_path, model=model, map_location=device, restore_rng=False)
print("[P-D5] ckpt step:", ckpt.get("global_step"), "tok_sha:", ckpt.get("tokenizer_sha256"), "scaler:", ckpt.get("scaler_state_dict"))

m_train = [json.loads(l)["loss"] for l in (ROOT / "nexus_20m_sft_run/metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["type"] == "train"]
print("[P-D5] train loss first/last5_mean/last:", m_train[0], sum(m_train[-5:])/max(1, len(m_train[-5:])), m_train[-1])

s1_manifest = json.loads((ROOT / "stem_v3_main_manifest.json").read_text(encoding="utf-8"))
s1_val_paths = [ROOT / "stem_v3_main_data/shards" / s["file"] for s in s1_manifest["shards"]["val"]["shards"]]
s1_val_ds = ShardedTokenDataset(s1_val_paths, context_length=CTX)
print("[P-D5] Stage-1 retention on SFT ckpt (baseline 2.9604 / 19.30):", evaluate_model(model, DataLoader(s1_val_ds, batch_size=32), device))

# P-D6: Per-source SFT val_loss, eval_report EOS/96-cap audit, A/B inference & GSM8K test exact match
val_ds = SFTDataset(SFT_DIR / "sft_val.jsonl", lambda t: TOK.encode(t).ids, CTX, EOS_ID, PAD_ID)
if len(val_ds) != len(val_rows):
    print(f"[P-D6] WARNING: val_ds ({len(val_ds)}) != val_rows ({len(val_rows)}); mapping kept indices cleanly.")
kept_rows = []
for r in val_rows:
    p_len = min(len(TOK.encode(r.get("prompt", "")).ids), max(0, (CTX + 1) - min(16, max(2, (CTX + 1) // 2))))
    r_len = len(TOK.encode(r["response"]).ids) + 1
    if min(p_len + r_len, CTX + 1) > p_len + 1:
        kept_rows.append(r)
assert len(kept_rows) == len(val_ds), f"Kept-index mismatch: {len(kept_rows)} vs {len(val_ds)}"
for src in ["smoltalk", "gsm8k", "stem_replay"]:
    idxs = [i for i, r in enumerate(kept_rows) if r.get("source") == src]
    print(f"[P-D6] val_loss[{src}] (n={len(idxs)}):", evaluate_model(model, DataLoader(Subset(val_ds, idxs), batch_size=32), device))
qa_idxs = [i for i, r in enumerate(kept_rows) if r.get("source") in ("smoltalk", "gsm8k")]
print(f"[P-D6] val_loss[qa_only] (n={len(qa_idxs)}):", evaluate_model(model, DataLoader(Subset(val_ds, qa_idxs), batch_size=32), device))

eval_rep = json.loads((ROOT / "nexus_20m_sft_run/eval_report.json").read_text(encoding="utf-8"))
print("[P-D6] Colab eval_report >=96 tok count:", sum(1 for s in eval_rep["qualitative_samples"] if s["generated_token_count"] >= 96), "/ 16")

for mode, add_nl, temp, rep_p in [("raw_sampled_rep1.15", False, 0.6, 1.15), ("nl_greedy_rep1.0", True, 0.0, 1.0)]:
    eos_hits = 0
    print(f"\n[P-D6] Mode={mode}")
    for qp in QUALITATIVE_PROMPTS[6:]:  # 10 SFT questions
        p_str = f"{qp}\n\n" if add_nl else qp
        g = generate_tokens(model, TOK.encode(p_str).ids, max_new_tokens=256, temperature=temp, top_k=25 if temp > 0 else None, repetition_penalty=rep_p, eos_token_id=EOS_ID, seed=42)
        stopped_eos = bool(g and g[-1] == EOS_ID)
        eos_hits += int(stopped_eos)
        print(f"  Q={qp!r} | len={len(g)} eos={stopped_eos} | {TOK.decode(g, skip_special_tokens=True)[:180]!r}")
    print(f"[P-D6] {mode} eos_hits={eos_hits}/10")
```
