# Exp-1b Curated SFT Dataset Preparation & Validation Report (`EXP1B_DATASET_VALIDATION_REPORT.md`)

- **Executive Decision:** **PASS — Validated & Ready for Exp-1b Training upon Explicit Approval; STOP GATE active**
- **Validation Status:** `PASSED_EXP1B_DATASET_PREP_AND_VALIDATION_ONLY` (live Colab output saved to `/content/drive/MyDrive/nexus-llm-runs/exp1b_live_results/exp1b_dataset_validation.json`)
- **Repo Commit / Execution State:** `git_commit: e88e9a4`, `training_launched: false`, `run_dir_reserved_empty: /content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_run`

---

## 1. Non-Overwriting Paths & Training Config Lock

All Exp-1b dataset artifacts were generated strictly in isolated Drive paths, leaving Stage-1 (`stem_v3_main_*`, `nexus_20m_main_run`), Stage-3 baseline (`stem_v3_sft_v3_*`, `nexus_20m_sft_v3_run`), Exp-0 (`exp0_live_results/`), and Exp-1a (`exp1a_no_ground_*`, `exp1a_live_results/`) untouched:

| Artifact Role | Path | Verification State |
| :--- | :--- | :--- |
| **Curated Dataset Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_data` (`sft_train.jsonl`, `sft_val.jsonl`) | Built at `e88e9a4` via [prepare_sft.py](../../../scripts/prepare_sft.py) |
| **Dataset Manifest** | `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_manifest.json` | Verified (`corpus_manifest_hash: abec0b28...`, `grounded_examples: 0`) |
| **Shared Stage-1 Tokenizer** | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` | Read-only; SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` |
| **Intended Init Checkpoint** | `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` | Verified present; unmodified |
| **Training Output Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_run` | **Reserved empty** (`training_launched: false`) |
| **Validation JSON** | `/content/drive/MyDrive/nexus-llm-runs/exp1b_live_results/exp1b_dataset_validation.json` | Saved; parity, dedup, decontam & token-share checks passed |

**Training Config Lock ([training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml)):** Verified unchanged (`run_name: nexus-20m-stem-sft-v3`, `seed: 42`, `precision: fp16`, `batch_size: 32`, `gradient_accumulation_steps: 1`, `max_steps: 2000`, `learning_rate: 0.00012`, `min_learning_rate: 0.000012`, `weight_decay: 0.05`, `warmup_steps: 100`, `grad_clip: 1.0`, `log_interval: 50`, `eval_interval: 250`, `checkpoint_interval: 250`, `checkpoint_retention: 3`), paired with unchanged [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml).

---

## 2. Hashes, Global Counters & SmolTalk Curation Telemetry

### 2.1 Manifest Hashes & Global Counters (`Exp-1a` vs. `Exp-1b`)

| Metric | Exp-1a (`--grounded-fraction 0.0`) | Exp-1b (`Curated & Rebalanced`) | Delta / Status |
| :--- | :--- | :--- | :--- |
| **Tokenizer SHA-256** | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | **Exact match** |
| **Corpus Manifest Hash (`sft_train.jsonl`)** | `1127a7720367c46bf24240b670c6c879eabeb0b9a69f3e27226ed0c121f5c52e` | `abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3` | **Updated** (curated & rebalanced corpus) |
| **`grounded_examples`** | `0` | `0` | **Exact (`0` grounded rows)** |
| **`overlong_skipped`** | `38` | `10` | **`-28`** (`smoltalk` length pre-filtered) |
| **`decontaminated_dropped`** | `0` | `5` | **`+5`** (question-only decontam active) |
| **`duplicates_dropped`** | `0` | `2,359` | **`+2,359`** (canonical question dedup active) |

### 2.2 SmolTalk Curation & Rejection Breakdown
Configured via `curate_smoltalk=true`, `smoltalk_shuffle_buffer=10000`, `smoltalk_category_targets={"information-seeking": 2000, "reasoning": 1200, "math": 1000}`, `max_smoltalk_train_token_share=0.5`, `canonical_dedup=true`, `question_only_decontam=true`:

| Rejection Reason (`smoltalk_rejected_by_reason`) | Count (`600k` Max-Scan Cap) |
| :--- | :---: |
| `smoltalk_other_category` | `168,291` |
| `smoltalk_low_or_missing_quality` | `126,909` |
| `smoltalk_length` | `53,259` |
| `smoltalk_excluded_data_analysis` | `35,477` |
| `smoltalk_category_cap_reached` | `12,942` |
| `smoltalk_contains_code_block` | `5,665` |
| `smoltalk_trailing_followup` | `829` |
| `smoltalk_meta_refusal` | `30` |
| **Total Rejected (`smoltalk`)** | **`403,402`** |
| **Total Kept (`smoltalk`, train + val)** | **`3,762`** (`3,566` train + `196` val; `"category"` preserved per row) |

---

## 3. Train vs. Validation Split & Supervised-Token Rebalance (`Exp-1b` vs. `Exp-1a`)

Both `manifest["curation"]` and independent `SFTDataset` verification ([nexus/data/sft.py](../../../nexus/data/sft.py)) matched identically (`dropped_overlong = 0`, `skipped_short = 0` on both splits). Baseline Exp-1a metrics are sourced from [EXP1A_DATASET_VALIDATION_REPORT.md](../exp1a/EXP1A_DATASET_VALIDATION_REPORT.md).

### 3.1 Train Split (`sft_train.jsonl`)

| Metric | Exp-1a (`grounded=0.0`) | Exp-1b (`Curated & Rebalanced`) | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Total train rows** | `19,122` | `11,329` | `-7,793` (`smoltalk` curated/deduped) |
| **`smoltalk` rows / row share** | `11,384` (`59.5335%`) | `3,566` (`31.4767%`) | `-7,818` rows (`-28.0568 pp`) |
| **`gsm8k` rows / row share** | `6,538` (`34.191%`) | `6,563` (`57.931%`) | `+25` train rows (`-1` decontam, canonical split shift) |
| **`stem_replay` rows / row share** | `1,200` (`6.2755%`) | `1,200` (`10.5923%`) | **Exact (`1,200` rows preserved)** |
| **Total train supervised tokens (`targets != -100`)** | `3,370,432` | `1,545,540` | `-1,824,892` (`-54.14%` total; `smoltalk` `-70.43%`) |
| — `smoltalk` supervised tokens / share | `2,595,125` (`76.9968%`) | **`767,419` (`49.6538%`)** | **`<= 50.0%` target met** (`rebalance_cap_dropped={}`) |
| — `gsm8k` supervised tokens / share | `559,990` (`16.6148%`) | **`562,804` (`36.4147%`)** | **`+19.7999 pp` share** |
| — `stem_replay` supervised tokens / share | `215,317` (`6.3884%`) | **`215,317` (`13.9315%`)** | **Exact tokens; `+7.5431 pp` share** |
| **Train `smoltalk_category_counts`** | Unfiltered (`math/reasoning/data-analysis=94.29%`) | `information-seeking=1,467` (`41.14%`), `reasoning=1,148` (`32.19%`), `math=951` (`26.67%`) | **`0` `data-analysis`**; `information-seeking` dominant |

### 3.2 Validation Split (`sft_val.jsonl`, Untouched by Train Rebalance Cap)

| Metric | Exp-1a (`grounded=0.0`) | Exp-1b (`Curated & Rebalanced`) | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Total val rows** | `961` | `515` | `-446` |
| **`smoltalk` rows / row share** | `616` (`64.0999%`) | `196` (`38.0583%`) | `-420` |
| **`gsm8k` rows / row share** | `345` (`35.9001%`) | `319` (`61.9417%`) | `-26` |
| **`stem_replay` rows** | `0` | `0` | **Exact (`0` leakage)** |
| **Total val supervised tokens (`targets != -100`)** | `170,617` | `68,566` | `-102,051` |
| — `smoltalk` supervised tokens / share | `140,904` (`82.585%`) | `41,728` (`60.8582%`) | Untouched by train cap |
| — `gsm8k` supervised tokens / share | `29,713` (`17.415%`) | `26,838` (`39.1418%`) | Untouched by train cap |
| **Val `smoltalk_category_counts`** | Unfiltered | `information-seeking=95`, `reasoning=52`, `math=49` | **`0` `data-analysis`** |

---

## 4. Deduplication & Question-Only Decontamination

- **Canonical Question Deduplication (`duplicates_dropped = 2,359`):**
  - `duplicates_dropped_by_source`: `{"smoltalk": 2359}`.
  - All `5` logged `duplicate_samples` verified exact canonical duplicate Magpie well-snail prompts retained once while redundant copies were dropped.
  - `train_val_canonical_overlap = 0` confirmed both in `manifest["curation"]` and independently across `sft_train.jsonl` vs. `sft_val.jsonl`.
- **Question-Only Decontamination (`decontaminated_dropped = 5`):**
  - `decontaminated_by_eval_source`: `{"sft_qa_prompts": 1, "diagnostic_benchmark": 3, "gsm8k_test": 1}`.
  - `decontaminated_by_train_source`: `{"smoltalk": 4, "gsm8k": 1}`.
  - All `5` logged `decontamination_samples`:
    1. `2x+5=11` (caught against `sft_qa_prompts` / algebra evaluation prompt)
    2. `socket` (caught against `diagnostic_benchmark`)
    3. `throughput/bandwidth` (caught against `diagnostic_benchmark`)
    4. `OSI` (caught against `diagnostic_benchmark`)
    5. `Bella bought stamps` vs. `Max bought stamps` (caught against `gsm8k_test`)
  - Independent post-build `SFTDataset` scan across `SFT_QA_PROMPTS` + [diagnostic_benchmark.json](../../../STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json) + `gsm8k_test` confirmed **`0` remaining leaks**.

---

## 5. Discrepancies & Observations

1. **`gsm8k` Total & Split Shift (`6,883 -> 6,882`, `6,538/345 -> 6,563/319`):**
   - `gsm8k` total dropped by `1` row (`6,883 -> 6,882`) solely due to `gsm8k_test` decontamination catching the `"Bella bought stamps"` vs. `"Max bought stamps"` problem.
   - `gsm8k` train/val split shifted from `6,538 / 345` (`5.01%` val) to `6,563 / 319` (`4.64%` val) solely because `--canonical-dedup` passes `canonicalize_question_key(q_key)` rather than raw `q_key` to `assign_split`.
2. **`information-seeking` Yield Within `600k` Max-Scan Cap:**
   - Under strict quality, length, code-block, trailing-`?`, and meta-refusal filters within `smoltalk_max_scan = 600,000` (`12,000 * 50`), `information-seeking` yielded `1,562` rows (`1,467` train + `95` val) vs. the `2,000` cap—still **`2.28x`** Exp-0's `685` total (`41.14%` of train `smoltalk` vs. `5.71%` in Exp-0).
   - Because natural curated `smoltalk` supervised tokens landed at **`49.6538%`** (`767,419 / 1,545,540`), `rebalance_cap_dropped` remained `{}` (`0` rows trimmed post-split).

---

## 6. Reproducibility CLI Command & Mandatory Stop Gate

Exact Colab command used via [prepare_sft.py](../../../scripts/prepare_sft.py):

```bash
python scripts/prepare_sft.py \
  --output-dir /content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_data \
  --manifest-path /content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_manifest.json \
  --tokenizer-config /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer_config.json \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --replay-jsonl /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_data/splits/train.jsonl \
  --smoltalk-target 12000 \
  --gsm8k-target 7000 \
  --replay-target 1200 \
  --context-length 512 \
  --grounded-fraction 0.0 \
  --seed 42 \
  --val-fraction 0.05 \
  --smoltalk-curate \
  --smoltalk-shuffle-buffer 10000 \
  --smoltalk-category-targets "information-seeking=2000,reasoning=1200,math=1000" \
  --max-smoltalk-train-token-share 0.50 \
  --canonical-dedup \
  --question-only-decontam \
  --decontaminate-benchmark-json STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json \
  --decontaminate-gsm8k-test
```

**Mandatory Stop Gate:**
- **STOP — `training_launched: false` and `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_run` remains empty.**
- Awaiting explicit user approval before launching Exp-1b training (`scripts/run_training.py train` with [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml) + [training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml) from `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt`) or committing/pushing `EXP1B_DATASET_VALIDATION_REPORT.md`.
