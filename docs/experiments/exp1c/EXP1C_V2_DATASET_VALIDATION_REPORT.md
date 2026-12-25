# Exp-1c v2 Rebuilt Math SFT Dataset Validation Report (`EXP1C_V2_DATASET_VALIDATION_REPORT.md`)

- **Executive Decision:** **PASS — Verified & Ready for Exp-1c v2 Training upon Explicit Approval; STOP GATE active**
- **Validation Status:** `PASSED_EXP1C_V2_DATASET_REBUILD_AND_VALIDATION_ONLY` (live Colab output saved to `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_live_results/exp1c_v2_dataset_validation.json`)
- **Repo Commit / Execution State:** `git_commit: 71afead54cb2cee523c934f951734497de54265d`, `training_launched: false`, `run_dir_reserved_empty: /content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run`

---

## 1. Non-Overwriting Paths & Training Config Lock

All Exp-1c v2 dataset artifacts were generated in isolated Drive paths, leaving Stage-1 (`stem_v3_main_*`, `nexus_20m_main_run`), Stage-3 baseline (`stem_v3_sft_v3_*`, `nexus_20m_sft_v3_run`), Exp-1a (`exp1a_no_ground_*`), Exp-1b (`exp1b_curated_sft_*`), and original Exp-1c (`exp1c_math_sft_data`, `exp1c_math_sft_manifest.json`) untouched:

| Artifact Role | Path | Verification State |
| :--- | :--- | :--- |
| **Exp-1c v2 Dataset Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_data` (`sft_train.jsonl`, `sft_val.jsonl`) | Rebuilt at `71afead54cb2cee523c934f951734497de54265d` via [prepare_sft.py](../../../scripts/prepare_sft.py) |
| **Exp-1c v2 Manifest** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_manifest.json` | Verified (`corpus_manifest_hash: 92e9202e...`, `grounded_examples: 0`) |
| **Shared Stage-1 Tokenizer** | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` | Read-only; SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` |
| **Intended Init Checkpoint** | `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` | Verified present; unmodified |
| **Training Output Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run` | **Confirmed empty** (`training_launched: false`) |
| **Validation JSON** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_live_results/exp1c_v2_dataset_validation.json` | Saved; parity, dedup, decontam, format & determinism checks passed |

**Training Config Lock ([training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml)):** Unchanged (`run_name: nexus-20m-stem-sft-v3`, `seed: 42`, `precision: fp16`, `batch_size: 32`, `gradient_accumulation_steps: 1`, `max_steps: 2000`, `learning_rate: 0.00012`, `min_learning_rate: 0.000012`, `weight_decay: 0.05`, `warmup_steps: 100`, `grad_clip: 1.0`, `log_interval: 50`, `eval_interval: 250`, `checkpoint_interval: 250`, `checkpoint_retention: 3`), paired with unchanged [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml).

---

## 2. Code Fix & Verification Summary (`71afead`)

- **Code changes:**
  - [sft.py](../../../nexus/data/sft.py): Added `_PRECEDING_EQ_RE = re.compile(r"=\s*(?:[$€£]\s*)?$")` and updated `_expand_solitary_calc_tags` so calculation tags following `=` + optional whitespace + optional `$`/`€`/`£` strip cleanly without duplicating the left-hand expression.
  - [test_sft_pipeline.py](../../../tests/test_sft_pipeline.py): Added `test_exp1c_v2_preceding_eq_currency_and_calc_edge_cases` testing exact rendered outputs across `= $<<...>>`, `=€<<...>>`, `= £<<...>>`, `= <<...>>`, whitespace variations (`=$`, `=  $ `), negative/decimal numbers, multi-calculation responses, solitary `$` / non-currency preservation, and legacy `preserve_solitary_calc=False`.
- **Verification before Colab rebuild:**
  - `uv run --no-sync ruff check nexus/data/sft.py` -> passed (`0` errors).
  - `git diff --check` -> exit `0`.
  - `uv run --no-sync pytest` -> **`55 passed in 53.40s`** (`0` skipped, `0` failed).

---

## 3. Dataset Hashes, Counts & Comparison vs. Original Exp-1c

Original Exp-1c values match [EXP1C_DATASET_VALIDATION_REPORT.md](EXP1C_DATASET_VALIDATION_REPORT.md) and `comparison_vs_exp1c` in the live Exp-1c v2 Colab output.

### 3.1 Hashes & Global Counters

| Metric | Original Exp-1c | Exp-1c v2 (Rebuilt) | Delta / Explanation |
| :--- | :--- | :--- | :--- |
| **Git Commit** | `9e74d0a91c8744872ad3f49878399fc2cd1eaa7b` | `71afead54cb2cee523c934f951734497de54265d` | `_PRECEDING_EQ_RE` currency fix |
| **Tokenizer SHA-256** | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | **Exact match** |
| **Corpus Manifest Hash (`sft_train.jsonl` SHA-256)** | `dde8957df1e073eb0a26bb825343efd0a59c0ec9cfc315321bd58031d5990951` | `92e9202ebc4ec03d9f62ecd4a8ed824ad75574abe815dddf830e7a2f76dfe4f8` | **Updated** (`1,662` train GSM8K rows cleaned + `1` recovered) |
| **`sft_val.jsonl` SHA-256** | — | `a26afa9c48cad8d3663c14b17b2d5c6559409aba7977cd86df417fc2da1b48e3` | Recorded (`66` val GSM8K rows cleaned) |
| **`grounded_examples`** | `0` | `0` | Exact parity |
| **`overlong_skipped`** | `10` | `10` | Exact parity |
| **`decontaminated_dropped`** | `7` | `7` | Exact parity (`smoltalk=4, gsm8k=1, math_drills=2`) |
| **`duplicates_dropped`** | `3,738` | `3,738` | Exact parity (`smoltalk=2359, math_drills=1379`) |
| **`gsm8k` total kept** | `6,881` | `6,882` | **`+1`** recovered (removing redundant LHS text brought `1` borderline row back under `1,150`-char limit; matches Exp-1b's `6,882`) |

### 3.2 Train Split (`sft_train.jsonl`)

| Metric | Original Exp-1c | Exp-1c v2 | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Total train rows** | `14,192` | `14,193` | **`+1`** (`gsm8k` recovered row) |
| **`smoltalk` rows / row share** | `3,566` (`25.1268%`) | `3,566` (`25.1251%`) | Exact `3,566` rows (`information-seeking=1,467`, `reasoning=1,148`, `math=951`) |
| **`gsm8k` rows / row share** | `6,562` (`46.2373%`) | `6,563` (`46.2411%`) | **`+1`** row (`1,662` modified, `1` recovered, `0` dropped) |
| **`math_drills` rows / row share** | `2,864` (`20.1804%`) | `2,864` (`20.179%`) | Exact `2,864` rows |
| **`stem_replay` rows / row share** | `1,200` (`8.4555%`) | `1,200` (`8.4549%`) | Exact `1,200` rows |
| **Total train supervised tokens (`targets != -100`)** | `1,685,457` | `1,660,904` | **`-24,553`** (redundant `expr = ` currency duplicates eliminated) |
| — `smoltalk` supervised tokens / share | `767,419` (`45.5318%`) | **`767,419` (`46.2049%`)** | **Exact `767,419` tokens; `<= 50.0%` satisfied** (`rebalance_cap_dropped={}`) |
| — `gsm8k` supervised tokens / share | `587,962` (`34.8844%`) | **`563,409` (`33.9218%`)** | `-24,553` tokens (`Exp-1b` was `562,804`) |
| — `math_drills` supervised tokens / share | `114,759` (`6.8088%`) | **`114,759` (`6.9094%`)** | Exact `114,759` tokens |
| — `stem_replay` supervised tokens / share | `215,317` (`12.775%`) | **`215,317` (`12.9638%`)** | Exact `215,317` tokens |

### 3.3 Validation Split (`sft_val.jsonl`, Untouched by Train Rebalance Cap)

| Metric | Original Exp-1c | Exp-1c v2 | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Total val rows** | `651` | `651` | Exact `651` rows (`smoltalk=196`, `gsm8k=319`, `math_drills=136`, `stem_replay=0`) |
| **Total val supervised tokens** | `74,848` | `73,846` | **`-1,002`** (`66` val GSM8K rows cleaned) |
| — `smoltalk` supervised tokens / share | `41,728` (`55.7503%`) | `41,728` (`56.5068%`) | Exact `41,728` tokens (`information-seeking=95`, `reasoning=52`, `math=49`) |
| — `gsm8k` supervised tokens / share | `27,858` (`37.2194%`) | `26,856` (`36.3676%`) | `-1,002` tokens |
| — `math_drills` supervised tokens / share | `5,262` (`7.0302%`) | `5,262` (`7.1256%`) | Exact `5,262` tokens |

---

## 4. Exact Before/After Calculation Examples & Integrity Checks

### 4.1 Live Before/After GSM8K Regression Samples

1. **Weng babysitting (`sft_train.jsonl`):**
   - **Original Exp-1c (`before_exp1c`):**
     `" Weng earns 12/60 = 12 / 60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = 0.2 * 50 = $10.\n\nFinal Answer: 10"`
   - **Exp-1c v2 (`after_exp1c_v2`):**
     `" Weng earns 12/60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $10.\n\nFinal Answer: 10"`
2. **Betty wallet (`sft_train.jsonl`):**
   - **Original Exp-1c (`before_exp1c`):**
     `" In the beginning, Betty has only 100 / 2 = 100 / 2 = $50.\nBetty's grandparents gave her 15 * 2 = 15 * 2 = $30.\nThis means, Betty needs 100 - 50 - 30 - 15 = 100 - 50 - 30 - 15 = $5 more.\n\nFinal Answer: 5"`
   - **Exp-1c v2 (`after_exp1c_v2`):**
     `" In the beginning, Betty has only 100 / 2 = $50.\nBetty's grandparents gave her 15 * 2 = $30.\nThis means, Betty needs 100 - 50 - 30 - 15 = $5 more.\n\nFinal Answer: 5"`
3. **Diagnostic regex count (`DUP_CURRENCY_STUTTER_RE = r"=\s*[^=\n]{1,40}=\s*[$€£]\d"`):**
   - Dropped from **`1,603 -> 45`** (train) and **`64 -> 1`** (val) across `gsm8k`. The heuristic also matches legitimate chained multi-step equations on one line (for example `total = a + b = $val`); `1,662` train and `66` val GSM8K rows were updated cleanly while `0` `<<...>>` calculation tags remain anywhere in `gsm8k` or `math_drills`.

### 4.2 Full Validation Gate Checklist

- **Canonical dedup & split overlap:** `train_val_canonical_overlap = 0`; `duplicates_dropped_by_source = {"smoltalk": 2359, "math_drills": 1379}`.
- **Question-only decontamination & post-build eval overlap:** `decontaminated_by_eval_source = {"sft_qa_prompts": 3, "diagnostic_benchmark": 3, "gsm8k_test": 1}`; independent post-build scan across `SFT_QA_PROMPTS` + [diagnostic_benchmark.json](../../../STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json) + `gsm8k_test` found **`0` leaks** (`{"train": {}, "val": {}}`).
- **Missing `Final Answer:` markers:** `0` on train and `0` on val across `gsm8k` and `math_drills`.
- **Calculation-tag leaks (`<<` / `>>`):** `0` on train and `0` on val across `gsm8k` and `math_drills`.
- **Deterministic hashes:** `train_sha256_match = true`, `val_sha256_match = true`.
- **Protected baselines untouched:** `["exp1a", "exp1b", "exp1c_manifest", "exp1c_train", "exp1c_val", "stage1", "stage3"]` SHA-256 checksums unchanged before and after rebuild.
- **Run directory clean:** `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run` confirmed empty (`training_launched: false`).

---

## 5. Reproducibility CLI Command & Mandatory Stop Gate

Exact Colab command executed via [prepare_sft.py](../../../scripts/prepare_sft.py):

```bash
python scripts/prepare_sft.py \
  --output-dir /content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_data \
  --manifest-path /content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_manifest.json \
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
- Awaiting explicit user approval before committing/pushing `EXP1C_V2_DATASET_VALIDATION_REPORT.md` or launching Exp-1c v2 training (`scripts/run_training.py train` with [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml) + [training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml) initialized from `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` against `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_data`).
