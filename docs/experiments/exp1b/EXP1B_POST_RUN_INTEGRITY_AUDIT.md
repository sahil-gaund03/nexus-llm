# Exp-1b Post-Run Integrity Audit (`EXP1B_POST_RUN_INTEGRITY_AUDIT.md`)

- **Final Verdict:** **`VALID WITH LIMITATIONS`**
- **Audit Scope & Compliance:** Strictly read-only forensic audit. Zero modifications to source code (`nexus/`, `scripts/`, `tests/`), configurations (`configs/`), datasets, checkpoints, Git history, or prior reports (`EXP0_BASELINE_RESULTS/`, `EXP1A_*`, `EXP1B_DATASET_VALIDATION_REPORT.md`, `EXP1B_RESULTS_REPORT.md`). No training run launched.
- **Audited Artifacts:** Commit `e6c1bf1`, live Colab training & evaluation outputs (`exp1b_curated_sft_run`, `exp1b_live_results`), [EXP1B_DATASET_VALIDATION_REPORT.md](EXP1B_DATASET_VALIDATION_REPORT.md), and [EXP1B_RESULTS_REPORT.md](EXP1B_RESULTS_REPORT.md).

---

## 1. Executive Summary of Audit Findings

Exp-1b executed faithfully as a **non-overwriting, single-variable Stage-3 SFT ablation initialized from Stage-1 `best_val.pt`** under unchanged hyperparameters (`configs/training_20m_sft_v3.yaml`) and verified dataset curation (`abec0b28...`, `49.6538% <= 50%` `smoltalk` train supervised tokens, `0` train/val or eval leaks). However, it carries **four material limitations** that must frame any conclusion:
1. Holding `max_steps=2000` and `lr=1.2e-4` fixed over a `54.14%`-smaller token pool (`1.55M` vs `3.37M`) raised dataset exposure from `~3.35` epochs (`Exp-1a`) to **`~5.65` epochs** (`(2000 * 32) / 11329`), overfitting `smoltalk` (`4.36 -> 7.38` val PPL), inflating `stage1_retention` drift (`30.09 -> 31.99`), and lowering `Mode A rep=1.12` EOS rate (`0.6667 -> 0.3704`).
2. `Exp-1b` `sft_val` PPL (`5.7712` on `515` curated rows) is **not apples-to-apples comparable** to `Exp-1a` (`4.3721` on `961` uncurated rows) without cross-evaluating Exp-1b on `Exp-1a`'s `sft_val.jsonl`.
3. `run_name` in `run_metadata.json` remains `"nexus-20m-stem-sft-v3"` across `Exp-0`, `Exp-1a`, and `Exp-1b` because `training_20m_sft_v3.yaml` was kept unmodified; experiments must be distinguished by `dataset_manifest_hash`, `git_commit`, and Drive directory.
4. Binary file SHA-256 checksums of the Drive `.pt` checkpoints (`nexus_20m_main_run/checkpoints/best_val.pt` and `exp1b_curated_sft_run/checkpoints/best_val.pt`) are **Drive-gated / unrecorded locally** (`save_checkpoint` stores `tokenizer_sha256` and `dataset_manifest_hash` inside `.pt` payloads, not `.pt` file digests).

---

## 2. Experiment Initialization & Checkpoint Lineage

### 2.1 Initialization Checkpoint & Why Stage-1 Was Used Instead of Exp-1a
- **Actual Initialization Path:** `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` (Stage-1 pretrained checkpoint, `global_step=18000`, `parameter_count=17465088`, `best_val_loss=2.960358`, `perplexity=19.3049`; Colab stdout: `Starting fresh Exp-1b run initialized from /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt`).
- **Why Stage-1 `best_val.pt` Was Used Instead of `Exp-1a`'s Checkpoint:**
  - In [RECOMMENDED_IMPROVEMENT_PLAN.md](../../../STAGE6A_ACCURACY_AUDIT/RECOMMENDED_IMPROVEMENT_PLAN.md#L69-L78), `line 72` states: `Baseline checkpoint: Exp-1a winner checkpoint (run trained from Stage-1 best_val.pt).` That designates `Exp-1a` as the **evaluation comparison baseline**, while the parenthetical `(run trained from Stage-1 best_val.pt)` specifies that every `Exp-1*` data ablation restarts training weights cleanly from **Stage-1 `best_val.pt`**.
  - Initializing `Exp-1b` from `Exp-1a`'s already fine-tuned SFT weights (`step=2000`, `stage1_retention` already drifted from `19.30 -> 30.09` under `77%` uncurated `smoltalk`) would stack `4,000` cumulative SFT steps and retain `Exp-1a` conditioning, invalidating single-variable causal attribution.
- **Lineage Verdict:** **Valid single-variable SFT branch from Stage-1** (`Exp-0`, `Exp-1a`, and `Exp-1b` all share identical Stage-1 `best_val.pt` starting weights and can be cleanly compared as parallel SFT treatments).

### 2.2 Checkpoint Metadata & Integrity Verification
- **Load-Time Invariants Verified (`nexus/training/train.py:118-146`):** `--init-from` verifies matching `tokenizer_sha256` (`ae748482...`) and all `7` architectural fields (`vocab_size=8000`, `context_length=512`, `n_layers=8`, `n_heads=6`, `d_model=384`, `d_ff=1536`, `weight_tying=True`) before training starts at `global_step=0`.
- **Stage-1 Input Checkpoint (`nexus_20m_main_run/checkpoints/best_val.pt`):**
  - Verified metadata ([nexus_20m_stem_main_report.json](../../../experiments/logs/nexus_20m_stem_main_report.json)): `global_step=18000`, `parameter_count=17465088`, `tokenizer_sha256=ae748482...`, `dataset_manifest_hash=35c29a21c2dabc4c880e33df3bdfc117dcc3307f802f3ac7c6e89b81f972c78a`.
  - Binary `.pt` file SHA-256: **`UNAVAILABLE LOCALLY (Drive-gated)`** (`nexus/training/checkpoint.py:78-96` does not write a `.pt` file digest, and no `sha256sum *.pt` was logged on Drive).
- **Exp-1b Output Checkpoint (`exp1b_curated_sft_run/checkpoints/best_val.pt`):**
  - Verified runtime metadata: `global_step=2000`, `parameter_count=17465088`, `best_val_loss=1.752877`, `tokenizer_sha256=ae748482...`, `dataset_manifest_hash=abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3`.
  - Binary `.pt` file SHA-256: **`UNAVAILABLE LOCALLY (Drive-gated)`**; exact periodic/best checkpoint step trajectory inside `metrics.jsonl` is also Drive-gated (`best_val_loss == last_val_metrics["val_loss"] = 1.752877` indicates `step=2000` achieved or tied best validation loss).

---

## 3. Dataset Identity, Provenance, Curation & Split Verification

- **Manifest & Files:** `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_manifest.json`, `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_data/sft_train.jsonl`, and `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_data/sft_val.jsonl`.
- **Manifest Hash Chain:** `corpus_manifest_hash` ([nexus/data/sft.py:1034](../../../nexus/data/sft.py#L1034)) = SHA-256 of `sft_train.jsonl` = **`abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3`**, exact match across `exp1b_curated_sft_manifest.json`, `run_metadata.json`, and `exp1b_summary.json` (distinct from `Exp-1a`'s `1127a772...` and `Exp-0`'s `6f8f74c1...`).
- **Tokenizer Hash:** `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` (identical across Stage-1, Stage-3, Exp-1a, Exp-1b).
- **Approved Exp-1b Curation Verified:** `grounded_examples=0`, `curate_smoltalk=true`, `smoltalk_shuffle_buffer=10000`, `smoltalk_category_targets={"information-seeking": 2000, "reasoning": 1200, "math": 1000}`, `max_smoltalk_train_token_share=0.5`, `canonical_dedup=true`, `question_only_decontam=true`.
- **SmolTalk Filtering Rules & Exclusions (`403,402` rejected over `600k` raw scan; `3,762` kept across splits):**
  - `smoltalk_other_category`: `168,291`
  - `smoltalk_low_or_missing_quality`: `126,909`
  - `smoltalk_length`: `53,259`
  - `smoltalk_excluded_data_analysis`: `35,477` (`0` kept)
  - `smoltalk_category_cap_reached`: `12,942`
  - `smoltalk_contains_code_block`: `5,665`
  - `smoltalk_trailing_followup`: `829`
  - `smoltalk_meta_refusal`: `30`
  - Plus `overlong_skipped=10` (per-source split of `10` overlong rows is Drive-gated inside `manifest`).
- **Deterministic Question-Only Deduplication & Decontamination:**
  - `duplicates_dropped=2,359` (`smoltalk=2,359`), `train_val_canonical_overlap=0`.
  - `decontaminated_dropped=5` (`sft_qa_prompts=1`, `diagnostic_benchmark=3`, `gsm8k_test=1`; `smoltalk=4`, `gsm8k=1`); independent post-build `SFTDataset` scan confirmed `0` leaks against all `3` evaluation sets (`SFT_QA_PROMPTS`, `diagnostic_benchmark.json`, `gsm8k_test`).
- **Train vs. Validation Row & Supervised-Token Breakdown (`targets != -100`, `SFTDataset` verified `dropped_overlong=0`, `skipped_short=0`):**

| Split & Source | Rows | Row Share | Supervised Tokens (`targets != -100`) | Supervised Token Share | SmolTalk Category Breakdown |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train (`sft_train.jsonl`, total)** | **`11,329`** | `100.00%` | **`1,545,540`** | `100.00%` | — |
| — `smoltalk` (train) | `3,566` | `31.4767%` | `767,419` | **`49.6538%` (`<= 50%` PASS)** | `information-seeking: 1,467`, `reasoning: 1,148`, `math: 951` |
| — `gsm8k` (train) | `6,563` | `57.9310%` | `562,804` | `36.4147%` | — |
| — `stem_replay` (train) | `1,200` | `10.5923%` | `215,317` | `13.9315%` | — |
| **Val (`sft_val.jsonl`, total)** | **`515`** | `100.00%` | **`68,566`** | `100.00%` | — |
| — `smoltalk` (val) | `196` | `38.0583%` | `41,728` | `60.8582%` | `information-seeking: 95`, `reasoning: 52`, `math: 49` |
| — `gsm8k` (val) | `319` | `61.9417%` | `26,838` | `39.1418%` | — |
| — `stem_replay` (val) | `0` | `0.0000%` | `0` | `0.0000%` | — |

- **`<= 50%` Requirement Confirmed:** `767,419 / 1,545,540 = 49.6538% <= 50.0%` (`rebalance_cap_dropped={}`; train rebalance did not touch `sft_val.jsonl`). *(Note: `gsm8k` total shifted `6,883 -> 6,882` due to `1` `gsm8k_test` decontam match, and `train/val` shifted `6538/345 -> 6563/319` because `--canonical-dedup` hashes canonicalized questions in `assign_split`.)*

---

## 4. Training Metadata & Non-Overwriting Isolation

- **Why `run_name` Remains `nexus-20m-stem-sft-v3`:** `nexus/training/train.py:296` copies `"run_name": training_config.run_name` directly from the YAML file passed to `--train-config`. Because `Exp-1b` locked [training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml) unchanged, `run_metadata.json` records `nexus-20m-stem-sft-v3` despite targeting Exp-1b.
- **Confirmed Training Settings (`training_20m_sft_v3.yaml` == Colab `run_metadata.json`):** `seed=42`, `device=auto` (`cuda` / `Tesla T4`), `precision=fp16` (`torch.float16`), `batch_size=32`, `gradient_accumulation_steps=1`, `max_steps=2000`, `learning_rate=0.00012`, `min_learning_rate=1.2e-05`, `weight_decay=0.05`, `warmup_steps=100`, `grad_clip=1.0`, `log_interval=50`, `eval_interval=250`, `checkpoint_interval=250`, `checkpoint_retention=3`.
- **Unique & Non-Overwriting Directories Verified:** `exp1b_curated_sft_run/` and `exp1b_live_results/` were verified distinct from `nexus_20m_main_run`, `nexus_20m_sft_v3_run`, `nexus_20m_sft_run`, `exp1a_no_ground_run`, `exp0_live_results`, and `exp1a_live_results`.

---

## 5. Evaluation Methodology & Comparability Audit

### 5.1 Prompting, Decoding & Scoring Parity
- **Mode A vs. Mode B (`STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py:628-665`):**
  - Mode A formats `27` fixed questions as `"Question: {q}\nAnswer:"` (closed-book). Mode B prepends verified `reference_context` as `"Context: {ref}\nQuestion: {q}\nAnswer:"` (bypassing Stage-1 BM25). Continuation runs `6` raw prefix prompts.
  - Note: `eval_report.json`'s `grounded_qa_samples` ([scripts/run_training.py:357-362](../../../scripts/run_training.py#L357-L362)) still queries Stage-1 `BM25PassageRetriever(..., max_docs=25_000, min_matched_terms=2, min_score=0.0)`, which continues to retrieve off-topic passages—distinct from Mode B.
- **Identical Decoding & Scorer Conditions Confirmed (`Exp-1a` vs. `Exp-1b`):**
  - `stage6a_v2`: Both checkpoints ran identical deterministic greedy decoding (`temperature=0.0`, `top_k=None`, `max_new_tokens=192`, `penalty_scope="generated"`, `seed=42+idx`) under separate `repetition_penalty=1.0` and `1.12`, scored with identical `score_item_completion`.
  - `gsm8k_test[:100]`: Both ran identical greedy decoding (`T=0.0`, `rep_penalty=1.0`, `max_new_tokens=192`, `seed=42`) evaluated by both repo `extract_numeric_final_answer` (`182`) and hardened `extract_numeric_hardened` (`2/100` = `0.02` on both extractors).
  - `stage1_retention`: Both evaluated identically in FP32 across `2,750,464` tokens (`168` batches) on `stem_v3_main` val shards.

### 5.2 Causal Explanations: Validation PPL (`5.77` vs. `4.37`) and Stage-1 Retention (`31.99` vs. `30.09`)
- **Why Exp-1b `sft_val` PPL Is `5.7712` vs. Exp-1a's `4.3721`:**
  1. **Validation Composition & Difficulty Shift (Non-Comparable Val Sets):** `Exp-1a` `sft_val` (`961` ex / `170,617` tok) was `82.585%` uncurated `smoltalk` tokens (with duplicates, filler, `data-analysis`); `Exp-1b` `sft_val` (`515` ex / `68,566` tok) is `60.8582%` curated diverse `smoltalk` tokens (`smoltalk_shuffle_buffer=10000`) and `39.1418%` `gsm8k`.
  2. **Genuine `smoltalk` Overfitting (`ppl 4.3556 -> 7.3763`) vs. `gsm8k` Improvement (`4.4511 -> 3.9406`):** Running `2,000` steps (`64,000` batch examples) on `11,329` train rows (`5.65` passes per row vs `3.35` in `Exp-1a`) at `lr=1.2e-4` overfit the smaller `3,566`-row diverse `smoltalk` train split (`val_loss=1.9983`) while further lowering `gsm8k` validation loss (`1.3713`).
- **Why Stage-1 Retention PPL Increased (`30.0948 -> 31.9936`, `+6.31%`):**
  - `5.65` full-weight passes at peak `lr=1.2e-4` increased catastrophic forgetting relative to `Exp-1a` (`3.35` passes), while `stem_replay` (`1,200` `openstax`-only snippets repeated `5.65x`, `13.93%` token share) still covers `0%` of `khanacademy`, `auto_math_text`, and `fineweb-edu` inside `stem_v3_main` val shards.

### 5.3 Side-by-Side Quantitative Comparison (`Exp-1a` vs. `Exp-1b`)

| Benchmark & Metric | Exp-1a (`grounded=0.0`) | Exp-1b (`curated, <=50%`) | Delta (`Exp-1b - Exp-1a`) |
| :--- | :---: | :---: | :---: |
| **`stage6a_v2` Mode A (`rep=1.0`)** `correctness` / `relevance` | `0.0741` / `0.1580` | **`0.0895` / `0.2222`** | **`+0.0154` / `+0.0642`** |
| **`stage6a_v2` Mode A (`rep=1.0`)** `eos` / `repeat_4gram` | `0.2963` / **`0.6413`** | **`0.3333`** / `0.6459` | `+0.0370` / `+0.0046` |
| **`stage6a_v2` Mode A (`rep=1.12`)** `correctness` / `relevance` | `0.1235` / `0.2568` | **`0.1636` / `0.3210`** | **`+0.0401` / `+0.0642`** |
| **`stage6a_v2` Mode A (`rep=1.12`)** `science` `correctness` | `0.1389` | **`0.3611`** | **`+0.2222`** |
| **`stage6a_v2` Mode A (`rep=1.12`)** `eos` / `repeat_4gram` | **`0.6667` / `0.3785`** | `0.3704` / `0.4799` | `-0.2963` / `+0.1014` |
| **`stage6a_v2` Mode B (`rep=1.0`)** `correctness` / `relevance` | **`0.2593` / `0.4296`** | `0.2068` / `0.4049` | `-0.0525` / `-0.0247` |
| **`stage6a_v2` Mode B (`rep=1.12`)** `correctness` / `eos` / `rep4` | `0.3457` / `0.4074` / `0.4656` | **`0.3494` / `0.6296` / `0.3769`** | `+0.0037` / **`+0.2222`** / **`-0.0887`** |
| **Continuation (`rep=1.0` / `1.12`)** `correctness` | `0.3333` / **`0.6667`** | **`0.4167`** / `0.4167` | `+0.0834` / `-0.2500` |
| **`gsm8k_test[:100]` (`T=0.0, rep=1.0`)** repo & hardened EM | `2/100` (`0.02`) | `2/100` (`0.02`) | `0.00` (`0/5` `stage6a_v2` math) |
| **`gsm8k_test[:100]`** `eos` / `Final Answer:` / `rep4` | `0.65` / `0.61` / `0.5840` | **`0.66` / `0.66` / `0.5078`** | `+0.01` / `+0.05` / **`-0.0762`** |
| **`sft_val` `gsm8k` / `smoltalk` PPL** *(different val sets)* | `4.4511` / **`4.3556`** | **`3.9406`** / `7.3763` | `-0.5105` / `+3.0207` |
| **`stage1_retention` PPL (`2,750,464` tok)** | **`30.0948`** | `31.9936` | `+1.8988` (`+6.31%` worse) |

---

## 6. Unresolved Issues & Audit Gate

1. **Confounded Schedule Hyperparameters (`5.65` Epochs at `lr=1.2e-4`):** Fixed `max_steps=2000` over `11,329` train rows caused `smoltalk` val overfitting (`ppl 7.38`) and retention drift (`ppl 31.99`), confounding Mode A EOS stopping (`0.3704` at `1.12`). *(Planned target for `Exp-2a`: lower LR `1.2e-4 -> 4e-5`, `1.5–2.0` epochs, retention gate.)*
2. **No Cross-Evaluation on `Exp-1a` `sft_val.jsonl`:** Cannot compare `sft_val` perplexity apples-to-apples between `Exp-1a` and `Exp-1b` without an optional read-only eval pass on `exp1a_no_ground_data/sft_val.jsonl`.
3. **Unresolved Elementary Math & CS Domain Bleed:** `gsm8k_test` remains `2/100` and `stage6a_v2` math EM `0/5` (`<<calc>>` erasure + zero 1–2 step algebra drills -> targeted by `Exp-1c`), while `An algorithm is` still drifts into quadratic algebra prose.
4. **Drive-Gated Checksums & Logs:** Binary `.pt` SHA-256 digests (`Stage-1` & `Exp-1b` `best_val.pt`), `metrics.jsonl` per-step validation curves, and per-source breakdown of `overlong_skipped=10` remain on Drive (`UNAVAILABLE LOCALLY`).
5. **Local Untracked Reports:** [EXP1B_RESULTS_REPORT.md](EXP1B_RESULTS_REPORT.md) and this audit remain untracked locally (awaiting separate approval if to be committed).

**STOP — Strictly read-only audit complete. No files altered outside this report; no commits, pushes, or training runs executed. Awaiting explicit user approval before any next action (`Exp-1c`, optional cross-val eval, or committing reports).**
