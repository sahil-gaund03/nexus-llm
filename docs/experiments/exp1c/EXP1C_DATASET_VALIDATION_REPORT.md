# Exp-1c Curated & Math-Focused SFT Dataset Preparation & Validation Report (`EXP1C_DATASET_VALIDATION_REPORT.md`)

- **Executive Decision:** **PASS WITH QUALITY ISSUE IDENTIFIED — Fix `= $<<expr=val>>val` Stutter Before Launching Exp-1c Training (Recommended); STOP GATE active**
- **Validation Status:** `PASSED_EXP1C_DATASET_PREP_AND_VALIDATION_ONLY` (live Colab output saved to `/content/drive/MyDrive/nexus-llm-runs/exp1c_live_results/exp1c_dataset_validation.json`)
- **Repo Commit / Execution State:** `git_commit: 9e74d0a91c8744872ad3f49878399fc2cd1eaa7b`, `training_launched: false`, `run_dir_reserved_empty: /content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run`

---

## 1. Non-Overwriting Paths & Training Config Lock

All Exp-1c dataset artifacts were built strictly in isolated Drive paths, leaving Stage-1 (`stem_v3_main_*`, `nexus_20m_main_run`), Stage-3 baseline (`stem_v3_sft_v3_*`, `nexus_20m_sft_v3_run`), Exp-0 (`exp0_live_results/`), Exp-1a (`exp1a_no_ground_*`, `exp1a_no_ground_run`), and Exp-1b (`exp1b_curated_sft_*`, `exp1b_curated_sft_run`) untouched:

| Artifact Role | Path | Verification State |
| :--- | :--- | :--- |
| **Exp-1c Dataset Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_data` (`sft_train.jsonl`, `sft_val.jsonl`) | Built at `9e74d0a91c8744872ad3f49878399fc2cd1eaa7b` via [prepare_sft.py](../../../scripts/prepare_sft.py) |
| **Dataset Manifest** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_manifest.json` | Verified (`corpus_manifest_hash: dde8957d...`, `grounded_examples: 0`) |
| **Shared Stage-1 Tokenizer** | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` | Read-only; SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` |
| **Intended Init Checkpoint** | `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` | Verified present; unmodified |
| **Training Output Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run` | **Reserved empty** (`training_launched: false`) |
| **Validation JSON** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_live_results/exp1c_dataset_validation.json` | Saved; determinism, dedup, decontam, parity & token-share checks passed |

**Training Config Lock ([training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml)):** Unchanged (`run_name: nexus-20m-stem-sft-v3`, `seed: 42`, `precision: fp16`, `batch_size: 32`, `gradient_accumulation_steps: 1`, `max_steps: 2000`, `learning_rate: 0.00012`, `min_learning_rate: 0.000012`, `weight_decay: 0.05`, `warmup_steps: 100`, `grad_clip: 1.0`, `log_interval: 50`, `eval_interval: 250`, `checkpoint_interval: 250`, `checkpoint_retention: 3`), paired with unchanged [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml).

---

## 2. Hashes, Global Counters & Curation Telemetry (`Exp-1b` vs. `Exp-1c`)

| Metric | Exp-1b (`Curated & Rebalanced`) | Exp-1c (`+ Solitary Calc & 3,000 Math Drills`) | Delta / Status |
| :--- | :--- | :--- | :--- |
| **Tokenizer SHA-256** | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | **Exact match** |
| **Corpus Manifest Hash (`sft_train.jsonl`)** | `abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3` | `dde8957df1e073eb0a26bb825343efd0a59c0ec9cfc315321bd58031d5990951` | **Updated** (`math_drills` + calc formatting) |
| **`grounded_examples`** | `0` | `0` | **Exact (`0` grounded rows)** |
| **`overlong_skipped`** | `10` | `10` | **Exact parity** |
| **`decontaminated_dropped`** | `5` | `7` | **`+2`** (`math_drills` caught vs. `sft_qa_prompts`) |
| **`duplicates_dropped`** | `2,359` | `3,738` | **`+1,379`** (`math_drills` canonical dedup; `smoltalk` unchanged at `2,359`) |
| **`preserve_solitary_calc`** | `false` | `true` | Enabled |
| **`math_drills_target`** | `0` | `3,000` | `3,000` unique kept (`2,864` train + `136` val) |

**SmolTalk Rejection Breakdown (`smoltalk_rejected_by_reason`):** Exact parity with Exp-1b (`403,402` rejected; `3,762` kept across `3,566` train + `196` val):
- `smoltalk_other_category`: `168,291`
- `smoltalk_low_or_missing_quality`: `126,909`
- `smoltalk_length`: `53,259`
- `smoltalk_excluded_data_analysis`: `35,477`
- `smoltalk_category_cap_reached`: `12,942`
- `smoltalk_contains_code_block`: `5,665`
- `smoltalk_trailing_followup`: `829`
- `smoltalk_meta_refusal`: `30`

---

## 3. Train vs. Validation Split & Supervised-Token Rebalance (`Exp-1b` vs. `Exp-1c`)

Both `manifest["curation"]` and independent `SFTDataset` verification ([nexus/data/sft.py](../../../nexus/data/sft.py)) matched identically (`dropped_overlong = 0`, `skipped_short = 0` on both splits). Exp-1b numbers are sourced from [EXP1B_DATASET_VALIDATION_REPORT.md](../exp1b/EXP1B_DATASET_VALIDATION_REPORT.md) and `comparison_vs_exp1b` in the live Colab JSON.

### 3.1 Train Split (`sft_train.jsonl`)

| Metric | Exp-1b | Exp-1c | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Total train rows** | `11,329` | `14,192` | **`+2,863`** (`+2,864` `math_drills`, `-1` `gsm8k`) |
| **`smoltalk` rows / row share** | `3,566` (`31.4767%`) | `3,566` (`25.1268%`) | **Exact row parity** (`information-seeking=1,467`, `reasoning=1,148`, `math=951`) |
| **`gsm8k` rows / row share** | `6,563` (`57.931%`) | `6,562` (`46.2373%`) | `-1` row (expanded calc tag pushed `1` borderline answer over `1,150`-char limit) |
| **`math_drills` rows / row share** | `0` (`0%`) | `2,864` (`20.1804%`) | **`+2,864`** disjoint arithmetic/algebra/rate/GCD/percent drills |
| **`stem_replay` rows / row share** | `1,200` (`10.5923%`) | `1,200` (`8.4555%`) | **Exact row parity** (`1,200` rows preserved) |
| **Total train supervised tokens (`targets != -100`)** | `1,545,540` | `1,685,457` | **`+139,917`** (`+114,759` `math_drills`, `+25,158` `gsm8k`) |
| — `smoltalk` supervised tokens / share | `767,419` (`49.6538%`) | **`767,419` (`45.5318%`)** | **Exact `767,419` token parity; `<= 50.0%` satisfied** (`rebalance_cap_dropped={}`) |
| — `gsm8k` supervised tokens / share | `562,804` (`36.4147%`) | **`587,962` (`34.8844%`)** | `+25,158` tokens from calc expansion (`-1.5303 pp` share) |
| — `math_drills` supervised tokens / share | `0` (`0%`) | **`114,759` (`6.8088%`)** | New supervised math-drill signal |
| — `stem_replay` supervised tokens / share | `215,317` (`13.9315%`) | **`215,317` (`12.775%`)** | **Exact `215,317` token parity** |

### 3.2 Validation Split (`sft_val.jsonl`, Untouched by Train Rebalance Cap)

| Metric | Exp-1b | Exp-1c | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Total val rows** | `515` | `651` | **`+136`** (`math_drills` val rows) |
| **`smoltalk` rows / row share** | `196` (`38.0583%`) | `196` (`30.1075%`) | **Exact row parity** (`information-seeking=95`, `reasoning=52`, `math=49`) |
| **`gsm8k` rows / row share** | `319` (`61.9417%`) | `319` (`49.0015%`) | **Exact row parity** |
| **`math_drills` rows / row share** | `0` (`0%`) | `136` (`20.8909%`) | **`+136`** |
| **`stem_replay` rows** | `0` | `0` | **Exact (`0` leakage)** |
| **Total val supervised tokens (`targets != -100`)** | `68,566` | `74,848` | **`+6,282`** (`+5,262` `math_drills`, `+1,020` `gsm8k`) |
| — `smoltalk` supervised tokens / share | `41,728` (`60.8582%`) | `41,728` (`55.7503%`) | **Exact `41,728` token parity** |
| — `gsm8k` supervised tokens / share | `26,838` (`39.1418%`) | `27,858` (`37.2194%`) | `+1,020` tokens from calc expansion |
| — `math_drills` supervised tokens / share | `0` (`0%`) | `5,262` (`7.0302%`) | New val slice |

---

## 4. Integrity, Leakage, Determinism & Format Checks

- **Canonical Dedup & Split Hygiene:**
  - `duplicates_dropped_by_source`: `{"smoltalk": 2359, "math_drills": 1379}`. All `3,000` kept `math_drills` (`2,864` train + `136` val) and all `3,762` `smoltalk` rows have unique canonical keys.
  - `train_val_canonical_overlap`: `0` in manifest and independent split scan.
- **Question-Only Decontamination (`decontaminated_dropped = 7`):**
  - `decontaminated_by_eval_source`: `{"sft_qa_prompts": 3, "diagnostic_benchmark": 3, "gsm8k_test": 1}`.
  - `decontaminated_by_train_source`: `{"smoltalk": 4, "gsm8k": 1, "math_drills": 2}` (`math_drills` near-matches to `SFT_QA_PROMPTS` were caught and dropped before splitting).
  - Independent post-build scan across `SFT_QA_PROMPTS` + [diagnostic_benchmark.json](../../../STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json) + `gsm8k_test` confirmed **`0` remaining overlap** (`post_build_eval_overlap: {"train": {}, "val": {}}`).
- **Format & Reproducibility Checks:**
  - `calc_tag_leaks_in_gsm8k_or_drills = 0` (`<<` / `>>`) on both train and val.
  - `missing_final_answer_in_gsm8k_or_drills = 0` (`Final Answer:` present on every `gsm8k` and `math_drills` row in train and val).
  - `determinism`: `train_sha256_match = true`, `val_sha256_match = true`.
  - `protected_baselines_intact`: `["exp1a", "exp1b", "stage1", "stage3"]` SHA-256 checksums unchanged; `exp1c_math_sft_run` confirmed empty.

---

## 5. Finding Requiring Review Before Training (`= $<<expr=val>>val` Stutter Defect)

Inspection of the live `train.solitary_calc_samples` in Colab output revealed a real formatting bug in `_expand_solitary_calc_tags` ([nexus/data/sft.py](../../../nexus/data/sft.py#L124-L165)):

- **Observed defect in 2 of 3 sampled GSM8K training rows:**
  - Sample 2 (`Weng`): `"Weng earns 12/60 = 12 / 60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = 0.2 * 50 = $10."`
  - Sample 3 (`Betty`): `"In the beginning, Betty has only 100 / 2 = 100 / 2 = $50.\nBetty's grandparents gave her 15 * 2 = 15 * 2 = $30.\nThis means, Betty needs 100 - 50 - 30 - 15 = 100 - 50 - 30 - 15 = $5 more."`
- **Root cause:** Raw GSM8K frequently writes currency equations as `<lhs> = $<<expr=val>>val`. In `_expand_solitary_calc_tags` ([nexus/data/sft.py](../../../nexus/data/sft.py#L138-L152)), the redundancy check `if prev_line.rstrip().endswith("="):` fails when `$` sits between `=` and `<<`. It then hits the `$` branch and expands `$<<12/60=0.2>>0.2` into `12 / 60 = $0.2`, duplicating the LHS expression (`12/60 = 12 / 60 = $0.2`, `100 - 50 - 30 - 15 = 100 - 50 - 30 - 15 = $5`).
- **Secondary effect:** Expanding redundant LHS equations also inflated GSM8K token/char lengths slightly and pushed `1` borderline GSM8K row over `max_response_chars=1150` (`6,882 -> 6,881`).
- **Impact risk:** Training a `17.47M` model on redundant `expr = expr = $val` equations wastes math token capacity and encourages equation-stuttering loops — counterproductive to Exp-1c's arithmetic goal. Fix in `_expand_solitary_calc_tags` is surgical (treat trailing `= $` / `=\s*[$€£]?$` on `prev_line` identically to trailing `=`, keeping `$val` clean when LHS `=` is already written).

---

## 6. Reproducibility CLI Command & Mandatory Stop Gate

Exact Colab command executed via [prepare_sft.py](../../../scripts/prepare_sft.py):

```bash
python scripts/prepare_sft.py \
  --output-dir /content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_data \
  --manifest-path /content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_manifest.json \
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
  --decontaminate-gsm8k-test \
  --preserve-solitary-calc \
  --math-drills-target 3000
```

**Mandatory Stop Gate:**
- **STOP — `training_launched: false` and `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run` remains empty.**
- **Recommendation before training:** Approve a 2-line fix in `_expand_solitary_calc_tags` ([nexus/data/sft.py](../../../nexus/data/sft.py)) + unit test so `12/60 = $<<12/60=0.2>>0.2` renders cleanly as `12/60 = $0.2` instead of `12/60 = 12 / 60 = $0.2`, then rebuild cleanly (e.g. `exp1c_v2_math_sft_data` or clean rebuild of `exp1c_math_sft_data`) before launching Exp-1c training.
- Awaiting explicit user direction: **Option A (Recommended — fix `= $<<...>>` stutter & rebuild dataset)** or **Option B (launch training as-is on current `exp1c_math_sft_data`)**.
