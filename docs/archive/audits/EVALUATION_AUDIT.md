# NEXUS-LLM Stage-2.1 Evaluation Audit (`EVALUATION_AUDIT.md`)

**Audit Scope:** Area 4 — Validation metrics, loss normalization, training-vs-evaluation batch-count discrepancy (`36` vs `71` with identical `num_tokens: 242689`), validation-curve vs qualitative-failure divergence, and benchmark design.  
**Audited Baseline:** Stage-2 Educational Q&A SFT (`nexus-20m-stem-sft`, commit `8979781`, `17,465,088` parameters, `2,000` steps, Tesla T4 `fp16`, `779.018s`).  
**Audit Method:** Read-only code & log inspection of `D:\NEXUS-LLM` (at `HEAD` `8979781`), verification against verbatim Stage-2 Colab output in `ORIGINAL_REQUEST.md`, and read-only Python probes via `.venv\Scripts\python.exe`. **Zero tracked files, checkpoints, tokenizers, or datasets were modified, and no training was started.**

---

## Executive Summary & Epistemic Boundary

Stage-2 SFT produced a strictly monotonic validation curve from step `250` to `2,000` (`val_loss: 1.9649 → 1.8064`, `perplexity: 7.13 → 6.09`), yet the qualitative evaluation on 16 prompts exhibited semantic repetition, topic drift, wrong math answers, poor factuality, and weak instruction following.

This audit establishes three core conclusions:

1. **The `num_batches: 36` vs `71` discrepancy is completely explained and mathematically benign:** `cmd_train` evaluates with `train_cfg.batch_size = 32` (`ceil(1127 / 32) = 36` batches), whereas `cmd_evaluate` defaults to `--batch-size 16` (`ceil(1127 / 16) = 71` batches) because Colab Cell Group 10 omits `--batch-size`. Because `evaluate_model` (`nexus/evaluation/evaluate.py:38-44, 57`) performs token-weighted accumulation (`loss.item() * valid_tokens` summed across all `1,127` examples and divided by `total_tokens = 242,689`), both runs yield the exact same `num_tokens` and agree on `val_loss` to `1.46e-8` (float32 reduction-order noise).
2. **A falling single-scalar teacher-forced `val_loss` masks qualitative failure by construction:** Validation inputs already contain SFT's `f"{q}\n\n"` prompt boundary (hiding the missing-`\n\n` inference bug in `cmd_evaluate`), mix three distinct distributions (`53.27%` `smoltalk`, `31.19%` `gsm8k`, and `15.54%` `stem_replay` leaked from Stage-1 `train.jsonl`) into a single NLL scalar, and reward high-frequency conversational/prose fluency rather than arithmetic exactness, factual accuracy, or `<|eos|>` stop calibration.
3. **The evaluation harness lacks capability, forgetting, and stopping-diagnostic metrics:** `cmd_evaluate` mixes 6 Stage-1 raw continuation prefixes with 10 SFT questions inside `QUALITATIVE_PROMPTS`, truncates reasoning at `EVAL_MAX_NEW = 96`, decodes only with single-seed stochastic sampling (`temp=0.6, top_k=25, rep_penalty=1.15, seed=42`) without a greedy (`temp=0.0`) baseline, strips `<|eos|>` via `skip_special_tokens=True`, and measures zero task accuracy or Stage-1 perplexity retention.

### Epistemic Classification

| Evidence Class | What Is Locally Verified (`D:\NEXUS-LLM` + `ORIGINAL_REQUEST.md`) | What Is Drive-Artifact-Gated (Not Locally Present) |
| :--- | :--- | :--- |
| **Code & Configs** | `nexus/evaluation/evaluate.py`, `perplexity.py`, `generate.py`, `scripts/run_training.py`, `nexus/training/train.py`, `nexus/data/sft.py`, `nexus/model/transformer.py`, `configs/training_20m_sft.yaml`, `notebooks/nexus_colab_training.ipynb`, `tests/*.py` | — |
| **Colab Output & Logs** | Verbatim Stage-2 build/run/eval numbers in `ORIGINAL_REQUEST.md:47-50`; Stage-1 log in `experiments/logs/nexus_20m_stem_main_report.json` | Full `eval_report.json` completion strings, per-source `val_loss` on `sft_val.jsonl`, Stage-1 `stem_v3_main` val perplexity of the Stage-2 checkpoint, `<\|eos\|>` hit rate, and prompt overlap with `sft_train.jsonl` (files live on Google Drive under `/content/drive/MyDrive/nexus-llm-runs/`). |

---

## 1. Reconciliation of `num_batches: 36` vs `71` (with Identical `num_tokens: 242689`)

### Side-by-Side Comparison

| Metric | Training-Loop Validation (`cmd_train` at step 2000) | Standalone Evaluation (`cmd_evaluate` on `best_val.pt`) | Delta / Reconciliation |
| :--- | :--- | :--- | :--- |
| **`batch_size`** | `32` (`configs/training_20m_sft.yaml:6`) | `16` (default `--batch-size 16` at `scripts/run_training.py:266`) | `2×` batch size difference |
| **`drop_last`** | `False` (PyTorch `DataLoader` default at `run_training.py:150`) | `False` (PyTorch `DataLoader` default at `run_training.py:190`) | All `1,127` val examples evaluated in both |
| **`num_batches`** | **`36`** (`35 × 32 + 7 = 1127`) | **`71`** (`70 × 16 + 7 = 1127`) | `ceil(1127/32)=36` vs `ceil(1127/16)=71` |
| **`num_tokens`** | **`242,689`** | **`242,689`** | Identical (`0` difference) |
| **`val_loss`** | `1.8063816448679908` | `1.80638163024442` | `1.462e-8` (FP32 reduction order) |
| **`perplexity`** | `6.088377615701349` | `6.088377526667529` | `8.903e-8` (`exp(val_loss)` exact) |
| **Autocast Precision** | **FP32** (`evaluate_model` at `train.py:214` is outside `autocast`) | **FP32** (`evaluate_model` at `run_training.py:191`, no `autocast`) | Same precision (`fp32`) in both evals |

### Exact Code-Path & Mathematical Trace

1. **Why `num_batches` differs (`36` vs `71`):**
   - **During training (`cmd_train`):** `scripts/run_training.py:149-153` constructs `val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)` with `drop_last=False` (default). In `configs/training_20m_sft.yaml:6`, `batch_size: 32`. For `1,127` validation examples (`ORIGINAL_REQUEST.md:47`), `35` full batches of `32` plus `1` remainder batch of `7` yield `35 * 32 + 7 = 1,127` examples across **`36` batches**.
   - **During standalone evaluation (`cmd_evaluate`):** `scripts/run_training.py:266` defines `p_eval.add_argument("--batch-size", type=int, default=16)`. Colab Cell Group 10 (`notebooks/nexus_colab_training.ipynb:758-781`) invokes `scripts/run_training.py evaluate` **without passing `--batch-size`**, so `args.batch_size = 16` at `run_training.py:190`. For `1,127` validation examples, `70` full batches of `16` plus `1` remainder batch of `7` yield `70 * 16 + 7 = 1,127` examples across **`71` batches**.
   - *(Note on `SFTDataset` filtering: `SFTDataset.__init__` at `nexus/data/sft.py:295-296` skips rows where `valid_len <= len(prompt_ids) + 1`. Because `35*32 + 7 = 1127` and `70*16 + 7 = 1127` share the remainder `7`, `len(val_ds)` is congruent to `7 (mod 32)`, i.e., `1,127` if 0 rows were skipped; exact `len(val_ds)` confirmation requires Drive access to `sft_val.jsonl` + `tokenizer.json`.)*

2. **Why `num_tokens` is identical (`242,689`) and `val_loss` matches to `1.46e-8`:**
   - Neither `cmd_train` nor Colab Cell Group 10 passes `--max-val-batches`, so `max_batches=None` in both calls (`train.py:215`, `run_training.py:191`).
   - Inside `NexusTransformer.forward` (`nexus/model/transformer.py:109-113`), batch loss is `F.cross_entropy(..., ignore_index=-100)`, whose default reduction is `'mean'` over all non-ignored (`targets != -100`) tokens in that batch:
     $$\mathcal{L}_b = \frac{1}{N_b} \sum_{t \in \text{valid}(b)} \ell_t, \qquad N_b = \text{count}(\text{targets}_b \neq -100)$$
   - Inside `evaluate_model` (`nexus/evaluation/evaluate.py:38-44, 57`), each batch's mean loss is multiplied back by `valid_tokens` ($N_b$) before summing across batches:
     $$\text{total\_nll} = \sum_{b=1}^{B} \text{float}(\mathcal{L}_b) \cdot N_b, \qquad \text{total\_tokens} = \sum_{b=1}^{B} N_b, \qquad \text{mean\_loss} = \frac{\text{total\_nll}}{\text{total\_tokens}}$$
   - Consequently, batch boundaries cancel algebraically, making `evaluate_model` **invariant to batch size** even when batches have uneven numbers of `-100` masked prompt/padding tokens and a partial final batch of 7 examples.
   - Note also precision: although `train_model` runs forward/backward training steps inside `torch.amp.autocast(dtype=torch.float16)` (`nexus/training/train.py:153-158`), its validation call `evaluate_model(...)` at `train.py:214` is **outside** the `autocast` block, so both `cmd_train` validation and `cmd_evaluate` run `evaluate_model` in **FP32**. The `1.462e-8` delta (`1.8063816448679908` vs `1.80638163024442`) is solely non-associative FP32/CUDA reduction order across `(32, 512)` vs `(16, 512)` batches, and `compute_perplexity` (`exp(mean_loss)`) reproduces both printed perplexities to `0.0` float64 error.

3. **Independent Verification (Read-Only Probe + Stage-1 Cross-Check):**
   - **Read-only local probe** (`.venv\Scripts\python.exe` on `NexusTransformer`, `N = 1,127` synthetic examples with variable `-100` mask lengths `1..13`, `seq_len = 16`):
     - `batch_size=32`: `{'val_loss': 4.168162344916926, 'perplexity': 64.59663663225177, 'num_tokens': 7871, 'num_batches': 36}`
     - `batch_size=16`: `{'val_loss': 4.168162308143942, 'perplexity': 64.59663425684074, 'num_tokens': 7871, 'num_batches': 71}`
     - `val_loss_diff = 3.677e-8`, `ppl_diff = 2.375e-6`, `num_tokens` identical (`7,871`).
   - **Stage-1 precedent (`experiments/logs/nexus_20m_stem_main_report.json:14, 57-62`):** Stage-1 showed the exact same pattern: `best_val_loss = 2.960357696017665` (`batch_size=32`) vs `cmd_evaluate` `val_loss = 2.960357708089492` (`batch_size=16`, `num_batches=336 = ceil(5372/16)`, `num_tokens=2,750,464`), differing by `1.207e-8`.

---

## 2. Why the Monotonic Validation Curve (`1.9649 → 1.8064`) Masks Severe Qualitative Failure

During Stage-2 SFT, validation loss fell monotonically at every 250-step checkpoint (`1.9649 → 1.9104 → 1.8761 → 1.8525 → 1.8329 → 1.8212 → 1.8125 → 1.8064`; PPL `7.13 → 6.09`). Yet this metric failed to detect five critical failure modes in generation:

1. **Teacher-forced validation never tests the inference prompt contract:** In `sft_val.jsonl`, every Q&A row already contains `prompt = f"{q}\n\n"` (`nexus/data/sft.py:91`). During validation (`evaluate_model`), the model receives the ground-truth `\n\n` boundary tokens inside `input_ids` and only predicts `resp_ids + [<|eos|>]` (`targets[:len(prompt_ids)-1] = -100`). In contrast, `cmd_evaluate` passes `QUALITATIVE_PROMPTS` raw **without `\n\n`** (`scripts/run_training.py:197-198`), placing the model out-of-distribution relative to SFT Q&A conditioning (making it continue the sentence like Stage-1 prose rather than switch into answer mode).
2. **Single-scalar NLL mixes heterogeneous sources and Stage-1 training leakage:** `evaluate_model` returns one aggregate `val_loss` over all `242,689` supervised tokens (`215.34` tokens/example, `42.06%` of `512` positions). Those tokens pool:
   - `smoltalk` (`12,000 / 22,527 = 53.27%` of built rows): conversational/educational Magpie prose;
   - `gsm8k` (`7,027 / 22,527 = 31.19%`): multi-step math ending in `Final Answer: ...`;
   - `stem_replay` (`3,500 / 22,527 = 15.54%`): sliced `text[:1600]` snippets from Stage-1 **`train.jsonl`** (`notebooks/nexus_colab_training.ipynb:516`) with `prompt=""` (`sft.py:198`), so ~5% (~175 docs) landed in `sft_val.jsonl` with **~100% supervised tokens** on text already trained ~`5.45` epochs in Stage-1 (`294,912,000 / 54,104,334`).
   Because there is no per-source `val_loss`, improvements on verbose `smoltalk` scaffolding or memorized `stem_replay` documents can drive aggregate `val_loss` down even if `gsm8k` mathematical accuracy is near zero.
3. **Token-level cross-entropy weights frequent boilerplate heavily and underweights critical answer tokens:** Under token-averaged NLL, predicting predictable filler tokens (`"Sure, here is..."`, `"To solve this problem..."`, punctuation, function words) reduces loss just as much per token as predicting the single decisive numeric answer after `Final Answer:` or the true factual predicate in a science definition. A single wrong digit (`150` vs `120`) or wrong scientific fact adds tiny NLL relative to 200+ fluent tokens, while completely failing the task.
4. **Silent EOS truncation in `SFTDataset` and hidden EOS telemetry in `cmd_evaluate`:** `SFTDataset` truncates `(prompt_ids + resp_ids)[:513]` (`sft.py:293`), which silently drops the trailing `<|eos|>` target on examples exceeding `513` tokens, while `stem_replay` supervises `<|eos|>` at arbitrary `text[:1600]` cutoffs (`sft.py:191`). At evaluation time, `cmd_evaluate` decodes with `skip_special_tokens=True` (`run_training.py:213`) and records only `generated_token_count` — hiding whether generations terminated naturally at `<|eos|>` or hit the `EVAL_MAX_NEW = 96` cap.
5. **No out-of-domain or forgetting check:** `cmd_evaluate` runs only on the SFT manifest (`stem_v3_sft_manifest.json`), never re-evaluating Stage-1 `stem_v3_main` validation perplexity (`2.9604` / `19.30` baseline) to quantify pretraining forgetting, and never computing any exact-match math or factual rubric score.

---

## 3. Benchmark Design Flaws in `QUALITATIVE_PROMPTS` and Decoding Protocol

Inspection of `scripts/run_training.py:20-39, 193-233, 268-272` and `notebooks/nexus_colab_training.ipynb:711-780` reveals five structural evaluation benchmark defects:

1. **Incoherent prompt-suite mix (`run_training.py:22-38`):** `QUALITATIVE_PROMPTS` concatenates two incompatible prompt styles without tagging or separate scoring:
   - **Prompts 1–6 (Stage-1 prefix-completion fragments):** `"Photosynthesis is"`, `"A computer network is"`, `"The water cycle"`, `"In mathematics, a prime number"`, `"A simple explanation of gravity:"`, `"An algorithm is"`. These are mid-sentence prefixes from Stage-1 pretraining, not Q&A instructions; SFT was trained on full questions ending in `"\n\n"`.
   - **Prompts 7–16 (SFT-style imperatives/questions):** `"Explain the water cycle."`, `"Why does ice float on liquid water?"`, `"What is the role of DNA in cells?"`, `"What is the Pythagorean theorem?"`, `"Explain how to find the greatest common divisor of 12 and 18."`, `"Solve for x: 2x + 5 = 15."`, `"Explain the difference between RAM and storage."`, `"How does binary search work?"`, `"If a car travels 60 km per hour for 2.5 hours, how far does it go?"`, `"Why does a plant die if placed in a dark closet for weeks?"`. These require `\n\n` conditioning to match SFT training, which `cmd_evaluate` strips/omits.
2. **Truncated `max_new_tokens` budget (`EVAL_MAX_NEW = 96`):** Colab Cell Group 10 sets `EVAL_MAX_NEW = 96` (`notebooks/nexus_colab_training.ipynb:712`; CLI default is even shorter at `48` in `run_training.py:268`). Under an 8k ByteLevel BPE tokenizer, 96 subword tokens are easily exhausted before a step-by-step GSM8K-style derivation reaches `Final Answer:`, conflating truncation with reasoning failure.
3. **Stochastic decoding without a deterministic greedy baseline (`run_training.py:199-209`):** Colab Cell Group 10 evaluates only with `temperature=0.6`, `top_k=25`, `repetition_penalty=1.15`, `seed=42`. Reusing `seed=42` per prompt still draws stochastic samples from a noisy small-model distribution (`17.47M` params) without comparing against greedy (`temperature=0.0`, `repetition_penalty=1.0`) decoding, making it impossible to separate model knowledge/calibration errors from sampling variance and `repetition_penalty=1.15` suppression of repeated numbers/terms.
4. **Weak repetition & quality telemetry (`run_training.py:42-46, 210-217`):** Only `distinct_2` (unique bigram ratio) is logged. `distinct_2` misses 3-gram/4-gram phrase loops, semantic repetition (rephrasing the same sentence without repeating exact 2-grams), topic drift, and `<|eos|>` termination rate.
5. **Unverified prompt contamination:** No check verifies whether prompts in `QUALITATIVE_PROMPTS` (e.g., `"What is the Pythagorean theorem?"` — which literally appears verbatim in `tests/test_sft_pipeline.py:21` as an illustrative SmolTalk question — or `"Solve for x: 2x + 5 = 15."`, `"If a car travels 60 km per hour for 2.5 hours, how far does it go?"`) appear verbatim or near-verbatim in `sft_train.jsonl` or `sft_val.jsonl`. *(Drive-artifact-gated uncertainty.)*

---

## 4. Identified Problems (Mandatory 6-Field Diagnostic Schema)

### Problem 4.1 — Batch-Count Discrepancy (`36` vs `71`) and Unrecorded Eval Normalization / Precision Context

- **Evidence:**
  - `ORIGINAL_REQUEST.md:48`: `cmd_train` logged `last_val_metrics={'val_loss': 1.8063816448679908, 'perplexity': 6.088377615701349, 'num_tokens': 242689, 'num_batches': 36}`.
  - `ORIGINAL_REQUEST.md:50`: `cmd_evaluate` logged `validation={'val_loss': 1.80638163024442, 'perplexity': 6.088377526667529, 'num_tokens': 242689, 'num_batches': 71}`.
  - `configs/training_20m_sft.yaml:6` sets `batch_size: 32` (used by `cmd_train` at `scripts/run_training.py:150`). `scripts/run_training.py:266` defaults `--batch-size` to `16` (used by `cmd_evaluate` at `run_training.py:190` because `notebooks/nexus_colab_training.ipynb:758-781` omits `--batch-size`).
  - `nexus/evaluation/evaluate.py:38-44, 57` weights each batch by `valid_tokens = int((targets != ignore_index).sum().item())`.
  - Read-only Python probe (`.venv\Scripts\python.exe`, `N=1127`, variable `-100` masks): `bs=32` gave `num_batches=36, num_tokens=7871`; `bs=16` gave `num_batches=71, num_tokens=7871`; `val_loss_diff = 3.677e-8`.
  - Precedent in `experiments/logs/nexus_20m_stem_main_report.json:14, 58-62`: Stage-1 `best_val_loss=2.960357696017665` vs `cmd_evaluate` `val_loss=2.960357708089492` (`diff=1.207e-8`, `num_batches=336` at `bs=16` over `5,372` windows).
  - Note also `nexus/data/sft.py:295-296`: `SFTDataset` silently skips rows with `valid_len <= len(prompt_ids) + 1`, and `evaluate_model` does not report `num_examples` or `precision`.
- **Root cause or uncertainty:**
  - **Root cause (proven):** `36 = ceil(1127 / 32)` vs `71 = ceil(1127 / 16)` with identical `drop_last=False`. Token-weighted averaging cancels batch boundaries exactly; the `1.46e-8` delta is FP32/CUDA floating-point reduction order (both `train.py:214` and `run_training.py:191` run `evaluate_model` in FP32 outside `torch.amp.autocast`).
  - **Bounded uncertainty (Drive-gated):** Whether `0` vs a multiple-of-32 (none possible here below 32 without changing remainder 7, so `0` if `<32` skipped) examples were dropped by `sft.py:295-296` cannot be confirmed without reading `sft_val.jsonl` + `tokenizer.json` on Drive.
- **Severity:** **Medium** (the `val_loss` and `perplexity` values themselves are mathematically sound and consistent, but the unexplained `36` vs `71` discrepancy and missing `num_examples`/`eval_batch_size`/`eval_precision` fields create audit confusion, and silent row skipping in `SFTDataset` lacks telemetry).
- **Recommended fix:**
  1. Pass `--batch-size 32` explicitly in Colab Cell Group 10 (`notebooks/nexus_colab_training.ipynb:758-780`) or align `cmd_evaluate` default `--batch-size` with training evaluation.
  2. Add `"num_examples": len(dataloader.dataset)`, `"batch_size": dataloader.batch_size`, and `"eval_precision": "fp32"` to `evaluate_model` / `cmd_evaluate` report metadata, and record `skipped_short_examples` in `SFTDataset`.
- **Expected impact:** Eliminates `num_batches` discrepancies between `run_metadata.json` and `eval_report.json`, makes evaluation throughput/precision explicit, and prevents silent dataset shrinkage.
- **Verification test:** Assert in a unit test on `evaluate_model` and `cmd_evaluate` with `len(val_ds) == 1127` that `batch_size=32` produces `num_batches == 36`, `batch_size=16` produces `num_batches == 71`, `num_tokens` is identical, `abs(val_loss_32 - val_loss_16) < 1e-6`, and `num_examples` is present in `report["validation"]`.

---

### Problem 4.2 — Teacher-Forced Validation Masks the Train-vs-Eval `\n\n` Prompt Format Mismatch

- **Evidence:**
  - `nexus/data/sft.py:91`: `extract_qa_pair` stores Q&A prompts as `f"{q}\n\n"`.
  - `nexus/data/sft.py:284-285, 304-305`: `SFTDataset` encodes `row["prompt"]` (which already includes `"\n\n"` for `smoltalk` and `gsm8k`) and masks `targets[:len(prompt_ids)-1] = -100`, so `val_loss` evaluates teacher-forced completions conditioned on the `"\n\n"` boundary being present.
  - `scripts/run_training.py:20-39, 197-198`: `cmd_evaluate` encodes `prompt_ids = tok.encode(prompt).ids` **without** appending `"\n\n"` (or any role template) before calling `generate_tokens`.
- **Root cause or uncertainty:**
  - **Root cause (proven):** Validation teacher-forcing reads pre-formatted `sft_val.jsonl` rows (`f"{q}\n\n"`), whereas `cmd_evaluate` feeds unformatted raw strings (`prompt`). Thus `val_loss` never tests the actual inference prompt path and cannot detect that Stage-2 Q&A conditioning (`\n\n` separator) is missing during qualitative generation.
  - **Bounded uncertainty (Drive-gated):** The exact quantitative degradation caused by omitting `"\n\n"` vs including `"\n\n"` on the 16 prompts requires running inference on Drive's `nexus_20m_sft_run/checkpoints/best_val.pt`.
- **Severity:** **Critical** (invalidates alignment between validation metrics and actual Stage-2 inference behavior, directly contributing to Stage-1-like sentence continuation and topic drift in evaluation).
- **Recommended fix:**
  1. Introduce a single shared prompt-formatting helper (e.g., `format_qa_prompt(question: str) -> str` matching whatever explicit Stage-3 chat/Q&A delimiters are adopted) used identically by `sft.py`, `cmd_evaluate`, and any inference wrapper.
  2. Add a prompt-formatting assertion in `cmd_evaluate` (and unit tests) verifying that SFT checkpoints are evaluated with the exact SFT prompt template.
- **Expected impact:** Immediately eliminates train/eval prompt distribution skew; makes qualitative and automated benchmark scores reflect true Stage-2 Q&A capability.
- **Verification test:** Add a unit test verifying `format_qa_prompt(q)` output in `build_sft_corpus` matches the string passed to `tok.encode(...)` in `cmd_evaluate`, and run a read-only Colab A/B probe comparing `best_val.pt` outputs on `QUALITATIVE_PROMPTS` with raw `prompt` vs `f"{prompt}\n\n"`.

---

### Problem 4.3 — Aggregate Single-Scalar `val_loss` Dilutes Signal Across Heterogeneous Sources and Leaked Stage-1 Replay

- **Evidence:**
  - `ORIGINAL_REQUEST.md:47`: `counts={'smoltalk': 12000, 'gsm8k': 7027, 'stem_replay': 3500}` (`22,527` total: `53.27%` `smoltalk`, `31.19%` `gsm8k`, `15.54%` `stem_replay`), yielding `val=1,127` and `num_tokens=242,689` (`215.34` valid tokens/example, `42.06%` of `512` context positions).
  - `notebooks/nexus_colab_training.ipynb:516` passes `stem_v3_main_data/splits/train.jsonl` as `REPLAY_JSONL`, and `nexus/data/sft.py:181-208` assigns ~`5%` (`~175` examples) to `sft_val.jsonl` with `prompt=""` and `text[:1600]` (`~400-512` supervised tokens/example — ~2× the average supervised token density of Q&A rows).
  - `nexus/evaluation/evaluate.py:12-63` and `scripts/run_training.py:191` compute only one aggregate `val_loss` and ignore `row["source"]` in `sft_val.jsonl`.
  - `nexus/data/sft.py:40` normalizes GSM8K final answers to `"\n\nFinal Answer: <ans>"` (a few tokens out of hundreds), so NLL across a whole example is dominated by intermediate prose tokens.
- **Root cause or uncertainty:**
  - **Root cause (proven):** Pooling `smoltalk`, `gsm8k`, and leaked Stage-1 `train.jsonl` replay (`prompt=""`, ~100% supervised) into one token-weighted NLL scalar allows fluent conversational phrasing and memorized Stage-1 prose to mask stagnant or degrading reasoning/factuality losses.
  - **Bounded uncertainty (Drive-gated):** Exact per-source `val_loss` (`smoltalk` vs `gsm8k` vs `stem_replay`), exact `stem_replay` token share in the `242,689` validation tokens, and `val_loss` excluding `stem_replay` reside in `sft_val.jsonl` on Google Drive.
- **Severity:** **Critical** (a monotonically falling aggregate `val_loss` of `1.9649 → 1.8064` misled run evaluation into treating checkpoint `step=2000` as uniformly improving while mathematical/factual capability failed).
- **Recommended fix:**
  1. Never route Stage-1 `train.jsonl` into `sft_val.jsonl` (source replay validation strictly from Stage-1 `val.jsonl`, or exclude `stem_replay` from SFT Q&A checkpoint selection).
  2. Extend `evaluate_model` / `cmd_evaluate` to report **per-source** `val_loss`, `perplexity`, `num_tokens`, and `num_examples` (`smoltalk`, `gsm8k`, and clean `stem_replay_val` separately), plus answer-only vs `Final Answer:` token NLL on `gsm8k`.
- **Expected impact:** Exposes source-specific regressions (e.g., if `gsm8k` plateaus while `smoltalk` drops) and prevents leaked Stage-1 training documents from inflating checkpoint selection metrics.
- **Verification test:** Unit test `evaluate_by_source` on a synthetic mixed `sft_val.jsonl` (`smoltalk`, `gsm8k`, `stem_replay`) verifying that per-source token counts sum to `num_tokens` and source-specific `val_loss` values are logged independently; plus a read-only Colab probe computing per-source `val_loss` on Drive's `sft_val.jsonl`.

---

### Problem 4.4 — Zero Capability, Math Exact-Match, Forgetting, or EOS-Stopping Metrics

- **Evidence:**
  - `scripts/run_training.py:210-233`: `cmd_evaluate` records only `val_loss`, `perplexity`, `num_tokens`, `num_batches`, and per-prompt `completion`, `generated_token_count`, `distinct_2`.
  - `scripts/run_training.py:213`: `tok.decode(gen_ids, skip_special_tokens=True)` strips `<|eos|>` (`id=3`) from logged completions, and `stopped_on_eos` / `hit_max_new_tokens` is not recorded.
  - Neither `cmd_evaluate` nor `notebooks/nexus_colab_training.ipynb:705-806` evaluates the Stage-2 checkpoint against Stage-1 `stem_v3_main_manifest.json` (whose Stage-1 baseline was `val_loss=2.9604, ppl=19.30`, `experiments/logs/nexus_20m_stem_main_report.json:58-59`), nor extracts `Final Answer:` on a held-out GSM8K test split, nor scores factual accuracy / instruction adherence.
- **Root cause or uncertainty:**
  - **Root cause (proven):** The Stage-2 evaluation script reused the Stage-1 pretraining evaluation harness (`cmd_evaluate`) with only `SFTDataset` loading and `QUALITATIVE_PROMPTS` added (`commit 8979781`), without adding generative task metrics, stopping diagnostics, or Stage-1 retention checks.
  - **Bounded uncertainty (Drive-gated):** Exact Stage-1 perplexity drift after SFT, exact GSM8K exact-match accuracy (`0%` vs low `%`), and exact fraction of the 16 Colab samples that hit `max_new_tokens=96` vs `<|eos|>` are gated on Drive's `best_val.pt` and `eval_report.json`.
- **Severity:** **Critical** (without generative accuracy, EOS-rate, and Stage-1 forgetting metrics, there is no objective Stage-2 pass/fail gate separating fluent hallucination from task competence).
- **Recommended fix:**
  1. Log `stopped_on_eos: bool`, `hit_max_new_tokens: bool`, and `eos_rate` across prompts in `cmd_evaluate`.
  2. Add a held-out **GSM8K test subset** (e.g., `200` examples from `openai/gsm8k` `test` split) evaluated with greedy decoding and numeric `Final Answer:` exact-match accuracy (`gsm8k_exact_match`).
  3. Add a **Stage-1 retention check** evaluating the SFT checkpoint on `stem_v3_main` validation shards (tracking `Δval_loss` / `Δppl` relative to Stage-1's `2.9604` / `19.30`).
  4. Add an explicit 0–2 human/rubric or deterministic unit-check scoring sheet for factual accuracy, relevance, and instruction following on held-out STEM Q&A prompts.
- **Expected impact:** Provides falsifiable, capability-grounded Stage-3 acceptance gates instead of relying solely on teacher-forced perplexity.
- **Verification test:** Unit test `cmd_evaluate` verifying `stopped_on_eos` is `True` when `eos_token_id` is emitted and `False` when `max_new_tokens` is reached, and verify `extract_final_number` + exact-match scorer on synthetic GSM8K completions (including negative, decimal, and comma-formatted answers).

---

### Problem 4.5 — Flawed `QUALITATIVE_PROMPTS` Suite, Truncating `max_new_tokens=96`, and Noisy Single-Seed Decoding

- **Evidence:**
  - `scripts/run_training.py:20-39`: `QUALITATIVE_PROMPTS` mixes 6 incomplete Stage-1 sentence-continuation prefixes (lines 22–27: `"Photosynthesis is"`, `"A computer network is"`, `"The water cycle"`, `"In mathematics, a prime number"`, `"A simple explanation of gravity:"`, `"An algorithm is"`) with 10 SFT questions/imperatives (lines 29–38), all iterated identically without prompt-type metadata.
  - `notebooks/nexus_colab_training.ipynb:712, 770-778`: runs with `EVAL_MAX_NEW = 96` (`48` default in CLI at `run_training.py:268`), `temperature = 0.6`, `top_k = 25`, `repetition_penalty = 1.15`, `seed = 42` — with no greedy (`temperature = 0.0`) run.
  - `scripts/run_training.py:42-46, 215`: logs only `distinct_2`, missing 3-gram/4-gram phrase repetition and semantic looping.
  - Overlap between `QUALITATIVE_PROMPTS` and `sft_train.jsonl` / `sft_val.jsonl` is unchecked (`nexus/data/sft.py` runs `ExactDeduplicator` only internally across `smoltalk`/`gsm8k`/`stem_replay`, never against `QUALITATIVE_PROMPTS`). Notice `"What is the Pythagorean theorem?"` (`run_training.py:32`) also appears as an example SmolTalk prompt in `tests/test_sft_pipeline.py:21`.
- **Root cause or uncertainty:**
  - **Root cause (proven):** `QUALITATIVE_PROMPTS` preserved Stage-1's 6 completion prefixes alongside 10 Phase-3 Q&A prompts (`NEXUS_MODEL_QUALITY_AUDIT.md:152-158`) without adapting formatting for SFT or separating Stage-1 continuation probes from SFT Q&A probes. `EVAL_MAX_NEW=96` is too short for multi-step math/explanation completions under 8k BPE, and single-seed stochastic decoding (`temp=0.6`, `rep_penalty=1.15`) confounds sampling variance and penalty-induced token distortion with model capability.
  - **Bounded uncertainty (Drive-gated):** Whether any of the 16 prompts (or near-paraphrases) actually appear inside Colab's `sft_train.jsonl` / `sft_val.jsonl` is gated on inspecting Drive files.
- **Severity:** **High** (distorts qualitative evaluation results, clips valid multi-step reasoning outputs prematurely, and blurs continuation vs instruction-following behavior).
- **Recommended fix:**
  1. Split evaluation prompts cleanly into: (a) a **Q&A / Reasoning Suite** formatted with the exact SFT template (and deduplicated against `sft_train.jsonl` + `sft_val.jsonl`), and (b) an optional **Stage-1 Continuation Retention Suite** for the 6 raw prefixes.
  2. Increase `max_new_tokens` to `192–256` (within `context_length=512`) so `<|eos|>` stopping can actually be observed on multi-step solutions.
  3. Run **paired decoding** in `cmd_evaluate`: deterministic greedy (`temperature=0.0, repetition_penalty=1.0`) as the primary capability baseline, plus optional sampled (`temp=0.6, top_k=25`) with multi-seed (`[42, 43, 44]`) stability reporting and `distinct_3` / `repeat_4gram_rate`.
- **Expected impact:** Separates genuine model capability from decoding noise, stops artificial truncation at 96 tokens, and detects repetition loops reliably.
- **Verification test:** Unit test verifying `QUALITATIVE_PROMPTS` decontamination check catches exact/fuzzy overlaps against a synthetic `sft_train.jsonl`, and verifying greedy + sampled dual-mode output structure in `eval_report.json`.

---

## 5. Read-Only Colab / Drive Probe Checklist (To Resolve Bounded Uncertainties)

Because `sft_train.jsonl`, `sft_val.jsonl`, `stem_v3_sft_manifest.json`, `tokenizer.json`, `best_val.pt`, and `eval_report.json` reside on Google Drive (`/content/drive/MyDrive/nexus-llm-runs/`), the following **read-only** diagnostic probes should be run in Colab before Stage-3 changes are finalized:

1. **Per-Source `val_loss` & `SFTDataset` Skip-Count Probe:** Load `stem_v3_sft_data/sft_val.jsonl` + `stem_v3_main_tokenizer/tokenizer.json`, count rows per `source` (`smoltalk`, `gsm8k`, `stem_replay`), verify whether `len(SFTDataset(val_jsonl)) == 1127` (`0` skipped), and run `evaluate_model` separately on each source (plus `smoltalk + gsm8k` excluding leaked `stem_replay`).
2. **EOS-Stopping & `eval_report.json` Inspection Probe:** Inspect `nexus_20m_sft_run/eval_report.json` on Drive to measure `generated_token_count == 96` hit rate across the 16 prompts and re-run `generate_tokens` with `skip_special_tokens=False`, `max_new_tokens=256`, comparing raw `prompt` vs `f"{prompt}\n\n"` and `temp=0.0, rep_penalty=1.0` vs `temp=0.6, rep_penalty=1.15`.
3. **Stage-1 Retention & GSM8K Exact-Match Probe:** Evaluate `nexus_20m_sft_run/checkpoints/best_val.pt` on `stem_v3_main_manifest.json` validation shards (compare against Stage-1 `val_loss=2.9604`, `ppl=19.30`) and on `200` `openai/gsm8k` `test` examples formatted with `f"{q}\n\n"`.
4. **Prompt Contamination Probe:** Check normalized exact and fuzzy (`token_jaccard >= 0.7`) overlap between all 16 `QUALITATIVE_PROMPTS` and `sft_train.jsonl` / `sft_val.jsonl`.
