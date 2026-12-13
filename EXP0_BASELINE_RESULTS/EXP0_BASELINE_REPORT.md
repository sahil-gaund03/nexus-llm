# Exp-0: Zero-Training Baseline Evaluation Report (`EXP0_BASELINE_REPORT.md`)

- **Executive Status:** `COMPLETED — Verified Read-Only Exp-0 Results on Google Colab & Drive`
- **Execution Environment:** Google Colab (`Tesla T4` CUDA, Google Drive mounted at `/content/drive/MyDrive/nexus-llm-runs/`)
- **Compliance Attestation:** Strictly zero-training, zero-modification baseline run. Zero changes made to `nexus/`, `scripts/`, `configs/`, `tokenizer/`, `notebooks/`, datasets, or checkpoints; all results written strictly to `/content/drive/MyDrive/nexus-llm-runs/exp0_live_results/`.

---

## 1. Purpose & Authorization Scope

Per `ORIGINAL_REQUEST.md` (Exp-0 Approval: Baseline Evaluation Only), Exp-0 is strictly authorized to establish an identical, reproducible performance baseline for **Stage-1** (`nexus-20m-stem-main`) and **Stage-3** (`nexus-20m-stem-sft-v3`) before any further training:

1. Locate Stage-1 and Stage-3 `best_val.pt` checkpoints in Google Drive and verify checkpoint integrity, model config (`configs/model_nexus_20m.yaml`), and tokenizer SHA-256 (`ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`).
2. Run `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py` (`stage6a_v2`: `27` QA items across 5 domains + `6` continuation items) identically on both checkpoints at `temperature=0.0`, `max_new_tokens=192`, and two separate decoding conditions (`repetition_penalty=1.0` and `repetition_penalty=1.12`), separating **Mode A (Closed-book)** and **Mode B (Verified Relevant-Context)**.
3. Run hardened GSM8K test evaluation (`extract_numeric_hardened` alongside repo `extract_numeric_final_answer`) and save raw model outputs.
4. Collect read-only dataset telemetry from Stage-3 Drive JSONL files (`sft_train.jsonl`, `sft_val.jsonl`).
5. **STOP after Exp-0** and await explicit approval before running `Exp-1a` or any training experiment.

All live checkpoint generations, `stage6a_v2` scores, `gsm8k_test[:100]` raw predictions, and Drive JSONL dataset telemetry were collected on Google Colab against mounted Google Drive artifacts and are recorded across [`EXP0_STAGE1_RESULTS.json`](EXP0_STAGE1_RESULTS.json), [`EXP0_STAGE3_RESULTS.json`](EXP0_STAGE3_RESULTS.json), [`EXP0_COMPARISON.md`](EXP0_COMPARISON.md), and [`EXP0_DATASET_TELEMETRY.md`](EXP0_DATASET_TELEMETRY.md).

---

## 2. Colab Verification Summary & Google Drive Artifact Inventory

### 2.1 Live Verification Summary
- **Tokenizer Integrity:** `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` verified SHA-256 **`ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`**.
- **Stage-1 & Stage-3 Checkpoints:** Verified both `best_val.pt` (`17,465,088` params; Stage-1 `global_step=18,000`; Stage-3 `global_step=2,000`) and Drive dataset manifest `6f8f74c18d7095b72fb7f0181adb68e1a97324dd6c66bafe4cc0bc010942bd42`.
- **Headline Findings from Live Exp-0 Execution:**
  1. **Stage-1 Never Had Closed-Book Q&A / Instruction Capability:** On identical `stage6a_v2` Mode A (`rep_penalty=1.0`), Stage-1 scored `correctness=0.0926`, `science=0.0`, `general_knowledge=0.0`, `instruction_following=0.0`, `eos_completion_rate=0.0`, `repeat_4gram=0.8920`, and `0/100` hardened GSM8K (`1/100` spurious repo match on random text `"eggs ... 2"`).
  2. **Stage-3 Taught Structure & Stopping, Not Factual Content:** Stage-3 raised `eos_completion_rate` (`0.0 -> 0.4815` Mode A / `0.5556` Mode B at `1.12`; `0.0 -> 0.61` on `gsm8k_test`), `final_answer_header_rate` (`0.0 -> 0.56`), and Mode A `instruction_adherence` (`0.1235 -> 0.3331`), while halving `repeat_4gram` (`0.8834 -> 0.4501`), yet Mode B (`0.1173`) failed to beat Mode A (`0.1111`) cleanly and `gsm8k_test` stayed at `2/100`.
  3. **Live Dataset Telemetry Exposed Three Root Causes (`drive_dataset_telemetry.json`):**
     - `smoltalk` accounts for **`77.00%`** (`2,595,125 / 3,370,432`) of train supervised tokens, and **`94.29%`** of kept `smoltalk` rows are `math` (`4,529`), `reasoning` (`3,828`), and `data-analysis` (`2,958`)—leaving ONLY **`685` (`5.71%`) `information-seeking` rows** across the corpus!
     - **`85.67%` (`1,602 / 1,870`)** of train grounded rows and **`86.61%` (`110 / 127`)** of val grounded rows have **`< 25%` answer-to-context term coverage** (`mean_ctx_a_cov = 0.1510`).
     - **`69.14%` (`4,759 / 6,883`)** of kept `gsm8k` rows lost a solitary `<<expr=val>>` arithmetic equation during cleaning.

### 2.2 Verified Google Drive Artifact Inventory (Colab Run)

| Artifact Category | Stage / Scope | Google Drive Path Used in Colab | Verification Status | Used For |
| :--- | :--- | :--- | :---: | :--- |
| **Checkpoint (Primary)** | Stage-1 | `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` | Verified (`step=18000`) | Stage-1 `stage6a_v2` & `gsm8k_test[:100]` evaluation |
| **Checkpoint (Primary)** | Stage-3 | `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_sft_v3_run/checkpoints/best_val.pt` | Verified (`step=2000`) | Stage-3 `stage6a_v2` & `gsm8k_test[:100]` evaluation |
| **Tokenizer & Config** | Shared | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` | Verified (`ae748482...`) | BPE encoding/decoding & token-level `repeat_4gram` |
| **Stage-3 Manifest & Data** | Stage-3 | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_manifest.json`, `stem_v3_sft_v3_data/sft_{train,val}.jsonl` | Verified (`6f8f74c1...`) | Read-only dataset telemetry & grounded/ungrounded stats |

---

## 3. Locally Verified Baseline Anchor (Source, Configs, Harness & Historical Logs)

Alongside the live Colab metrics, the following structural facts are **100% locally verified** from `d:\NEXUS-LLM`:

1. **Model Configuration (`configs/model_nexus_20m.yaml`):**
   - `name: "nexus-20m"`, `vocab_size: 8000`, `context_length: 512`, `n_layers: 8`, `n_heads: 6`, `d_model: 384`, `d_ff: 1536`, `dropout: 0.1`, `activation: "gelu"`, `norm_type: "layernorm"`, `positional_encoding: "learned"`, `bias: true`, `weight_tying: true`, `init_std: 0.02`.
   - Total parameters logged in both Stage-1 and Stage-3 reports: **`17,465,088`** (`14,195,712` core Transformer block params + `768` final LayerNorm + `3,072,000` tied token embeddings + `196,608` positional embeddings).
2. **Diagnostic Benchmark Readiness (`STAGE6A_ACCURACY_AUDIT/benchmark/`):**
   - `diagnostic_benchmark.json` (`benchmark_version: "stage6a_v2"`): **`27` QA items** across 5 domains (`math`: 6, `science`: 6, `computer_science`: 5, `general_knowledge`: 5, `instruction_following`: 5) + **`6` continuation items** (`STAGE1_CONTINUATION_PROMPTS`).
   - `benchmark_local_verification.json` (read-only harness self-test):
     - **GSM8K Extractor Edge-Case Verification:** Repo `extract_numeric_final_answer` passed **`7/17`** cases vs hardened `extract_numeric_hardened` passing **`17/17`** cases.
     - **Adversarial Scorer Verification:** **`5/5`** adversarial probes (`adv_inst01_one_word`, `adv_math01_bare_equals_fraction`, `adv_sci02_question_echo`, `adv_gk01_word_salad`, `adv_inst05_word_limit_violation`) passed (`scorer_adversarial_checks.passed == true`).
     - **Generation Mechanics Verification:** Flat-penalty greedy loop test confirmed `repeat_4gram=0.9231`, `stopped_on_eos=false` at `rep_penalty=1.12`.
3. **Pre-Existing Historical Colab Logs (`experiments/logs/` — NOT Exp-0 live outputs):**
   - **Stage-1 (`nexus_20m_stem_main_report.json`, commit `6fa8a1f`, step `18,000`, `294,912,000` tokens seen):** `val_loss=2.9604` (`perplexity=19.3049` on `2,750,464` tokens / `336` batches). Prior qualitative decoding used `max_new_tokens=48`, `temperature=0.6`, `top_k=25`, `repetition_penalty=1.15`; no Q&A or GSM8K evaluation was logged.
   - **Stage-3 (`nexus_20m_stem_sft_v3_report.json`, commit `c30f702`, step `2,000`, `3.35` epochs):** `sft_val` `val_loss=1.4791` (`perplexity=4.3891` on `170,617` tokens / `961` examples; `smoltalk=1.4761 / ppl 4.3759` across `616` examples / `140,904` tokens; `gsm8k=1.4934 / ppl 4.4522` across `345` examples / `29,713` tokens); `stage1_retention` `val_loss=3.3543` (`perplexity=28.6259` on `2,750,464` tokens, **`+48.28%` / `+0.3940` nats drift**); `gsm8k_test` = **`2/100` (`0.02`)** using the unhardened repo extractor at `rep_penalty=1.0`, without `eos_completion_rate` or `repeat_4gram` telemetry.

---

## 4. Diagnostic Taxonomy: Separating Model, Extraction, Retrieval, and Decoding Errors

To ensure Exp-0 measurements are interpreted rigorously, observed and mechanism-verified failure modes are separated into four non-overlapping error classes:

| Error Class | Confirmed Mechanisms & Evidence | What Exp-0 Live Run Isolates |
| :--- | :--- | :--- |
| **1. Model Errors** *(Parametric Knowledge, Capacity, Drift, Loop Initiation)* | - **Parametric science hallucination** (e.g., photosynthesis converting light into water, `STAGE6A_ACCURACY_AUDIT/ROOT_CAUSE_ANALYSIS.md:25` and `STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json:180`).<br>- **`14.20M`-core capacity & `8k` BPE multi-digit limits** (`8` layers, `d_model=384`, no digit splitting) vs `3–8`-step GSM8K word problems (`2/100`) and zero 1-step algebra drills (`2x + 5 = 15 -> x = 15, 5/2`).<br>- **Stage-1 distribution/representation drift** (`19.3049 -> 28.6259`, `+48.28%`, `+0.3940` nats) under `3.35`-epoch full-weight SFT at `lr=1.2e-4` (`2.4x` Stage-1 terminal `5e-5`) with `6.3%` `openstax`-only replay.<br>- **Unpenalized loop initiation at `rep_penalty=1.0`** when entropy collapses on weak/drifted topics. | Comparing Stage-1 vs Stage-3 on identical `stage6a_v2` **Mode A** at **`rep_penalty=1.0`** isolates Stage-1 baseline capacity from Stage-3 forgetting and isolates raw loop initiation from penalty artifacts. |
| **2. Answer-Extraction Errors** *(Scorer / Regex Failures)* | - `nexus/evaluation/evaluate.py:140-150` (`extract_numeric_final_answer`) fails **`10/17`** verified edge cases (`7/17` vs `17/17` in `extract_numeric_hardened`): trailing `.0` (`150.0 != 150`), leading `+` (`+18`), space after `$` (`$ 150 (total 3)` -> `3`), `$-50` (`-> 100`), bold Markdown `**150** (not 10)` (`-> 10`), fractions `5/2` (`-> 5` or `2`), unspaced subtraction `10-5` (`-> -5`), leading decimal `.5` (`-> 5`), and comma-only text returning `""` instead of `None`. | Running both `extract_numeric_final_answer` and `extract_numeric_hardened` over raw `gsm8k_test` and `stage6a_v2` outputs quantifies exact false negatives caused by formatting rather than arithmetic. |
| **3. Retrieval Errors** *(BM25 Index, Tokenization, Unthresholded Gate, Grounded Contamination)* | - `BM25PassageRetriever.from_jsonl` (`nexus/retrieval.py:118-140`) reads only the first **`15k`** (train) / **`25k`** (eval) sequential Stage-1 lines (`0% fineweb-edu`, `0% auto_math_text` in train) and **`[:2]`** opening paragraphs only.<br>- `_tokenize_terms` (`retrieval.py:53-54`) drops `len <= 1` math tokens (`x`, `5`, `2.5`) and omits framing stopwords (`difference`, `between`, `solve`, `weeks`).<br>- `cmd_evaluate` (`scripts/run_training.py:360`) uses `min_matched_terms=2, min_score=0.0` across all prompts including math, driving **4/10 logged collisions** (plant nutrition, Mars watercourses, capacitors, quadratic formula) plus a 5th dark-closet/plant-regression vulnerability reproduced in a local ~45-doc fixture.<br>- `1,997` training pairs attach `score >= 8.0` BM25 hits to context-unaware `smoltalk` responses with zero overlap/abstention checks. | `stage6a_v2` **Mode B** supplies verified `reference_context` (bypassing BM25) to measure true reading-comprehension capability separately from BM25 collisions; Drive JSONL probing quantifies answer-overlap inside the `1,997` training rows. |
| **4. Decoding Errors** *(Penalty Mechanics, Missing N-Gram Block, Overrides, Window Truncation)* | - Flat `torch.unique` `_apply_repetition_penalty` (`nexus/evaluation/generate.py:34-43`) at `1.12` scales all previously generated tokens equally—preserving argmax order inside 3–4-gram cycles and **sustaining** loops (`repeat_4gram=0.9231`, `eos=False` in local verification).<br>- `no_repeat_ngram_size` has **`0` occurrences** in `generate.py` despite `docs/EXPERIMENT_LOG.md:20` claiming `no_repeat_ngram_size=3` resolved looping.<br>- `cmd_evaluate` (`run_training.py:317, 370`) hardcodes `repetition_penalty=1.12` and `temperature=0.0` on Q&A/grounded eval while `_evaluate_gsm8k_test` (`line 175`) uses `1.0`, masking decoding differences.<br>- Latent `idx[:, -context_length:]` (`generate.py:84, 89`) silently slides past context `512` on longer prompts/generations (did not trigger in single-turn `<=192`-tok eval, but remains a latent guardrail hazard). | Running `stage6a_v2` at **`rep_penalty=1.0`** vs **`rep_penalty=1.12`** separately on both checkpoints directly measures how much looping is initiated by the model vs sustained/altered by flat `1.12`. |

---

## 5. Reproducibility Reference: Read-Only Colab/Drive Execution Commands

The live Exp-0 outputs were generated on Colab (`Tesla T4`, `/content/drive/MyDrive/nexus-llm-runs/exp0_live_results/`) using the equivalent read-only invocations of `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py`, `generate_tokens` + `extract_numeric_hardened` on `openai/gsm8k` `test[:100]`, and the Drive JSONL telemetry probe:

```bash
# 0. Verify checkpoint & tokenizer integrity (read-only)
sha256sum /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer_config.json
ls -lh /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt \
       /content/drive/MyDrive/nexus-llm-runs/nexus_20m_sft_v3_run/checkpoints/best_val.pt

# 1. Stage-1 stage6a_v2 (rep_penalty=1.0 and 1.12, T=0.0, max_new_tokens=192)
python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --max-new-tokens 192 --temperature 0.0 --repetition-penalty 1.0 --penalty-scope generated --seed 42 \
  --out EXP0_BASELINE_RESULTS/raw_stage1_rep1.0.json

python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --max-new-tokens 192 --temperature 0.0 --repetition-penalty 1.12 --penalty-scope generated --seed 42 \
  --out EXP0_BASELINE_RESULTS/raw_stage1_rep1.12.json

# 2. Stage-3 stage6a_v2 (rep_penalty=1.0 and 1.12, T=0.0, max_new_tokens=192)
python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_sft_v3_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --max-new-tokens 192 --temperature 0.0 --repetition-penalty 1.0 --penalty-scope generated --seed 42 \
  --out EXP0_BASELINE_RESULTS/raw_stage3_rep1.0.json

python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_sft_v3_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --max-new-tokens 192 --temperature 0.0 --repetition-penalty 1.12 --penalty-scope generated --seed 42 \
  --out EXP0_BASELINE_RESULTS/raw_stage3_rep1.12.json
```

*(Additionally, run a read-only Python probe in Colab using `generate_tokens` + `extract_numeric_hardened` + `extract_numeric_final_answer` + `repeat_ngram_rate` on `openai/gsm8k` `test[:100]` for both Stage-1 and Stage-3, and run the read-only JSONL telemetry probe on `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_data/sft_{train,val}.jsonl` defined in `EXP0_DATASET_TELEMETRY.md`.)*

---

## 6. Hard Stop Gate

**STOP — EXP-0 COMPLETE; AWAITING EXPLICIT APPROVAL FOR `Exp-1a`**

Per Exp-0 instructions:
- Do **not** proceed to `Exp-1a` or any training run without explicit user approval.
- Do **not** modify source code, configs, datasets, tokenizer, or checkpoints.
- `Exp-0` completed cleanly with full live baseline evidence; ready to begin `Exp-1a` (`prepare_sft.py --grounded-fraction 0.0` under unchanged `configs/training_20m_sft_v3.yaml`) upon explicit user sign-off.
