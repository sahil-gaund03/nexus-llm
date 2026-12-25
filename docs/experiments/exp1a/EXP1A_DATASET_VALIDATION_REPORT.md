# Exp-1a Dataset Preparation & Parity Validation Report (`EXP1A_DATASET_VALIDATION_REPORT.md`)

- **Executive Decision:** **PASS — Validated & Ready for Exp-1a Training upon Explicit Approval; STOP GATE active**
- **Validation Status:** `PASSED_EXP1A_DATASET_PREP_AND_PARITY_ONLY` (live Colab output saved to `/content/drive/MyDrive/nexus-llm-runs/exp1a_live_results/exp1a_dataset_validation.json`)
- **Repo Commit / Execution State:** `git_commit: b303b17`, `training_launched: false`, `run_dir_reserved_empty: /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run`

---

## 1. Non-Overwriting Paths & Training Config Lock

All Exp-1a dataset artifacts were written strictly to isolated Drive locations without modifying any Stage-1 (`stem_v3_main_*`, `nexus_20m_main_run`), Stage-3 baseline (`stem_v3_sft_v3_*`, `nexus_20m_sft_v3_run`), or Exp-0 (`exp0_live_results/`) files:

| Artifact Role | Exp-1a Non-Overwriting Drive Path | Verification State |
| :--- | :--- | :--- |
| **Prepared Dataset Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_data` (`sft_train.jsonl`, `sft_val.jsonl`) | Built with `--grounded-fraction 0.0` via [prepare_sft.py](../../../scripts/prepare_sft.py) |
| **Dataset Manifest** | `/content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_manifest.json` | Verified (`grounded_examples: 0`, `corpus_manifest_hash: 1127a772...`) |
| **Shared Stage-1 Tokenizer** | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` | Read-only; SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` |
| **Training Output Dir** | `/content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run` | **Reserved empty** (`training_launched: false`) |
| **Validation JSON** | `/content/drive/MyDrive/nexus-llm-runs/exp1a_live_results/exp1a_dataset_validation.json` | Saved; parity & determinism checks passed |

**Training Config Lock ([training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml)):** Verified unchanged relative to Exp-0 / Stage-3 (`run_name: nexus-20m-stem-sft-v3`, `seed: 42`, `device: auto`, `precision: fp16`, `batch_size: 32`, `gradient_accumulation_steps: 1`, `max_steps: 2000`, `learning_rate: 0.00012`, `min_learning_rate: 0.000012`, `weight_decay: 0.05`, `warmup_steps: 100`, `grad_clip: 1.0`, `log_interval: 50`, `eval_interval: 250`, `checkpoint_interval: 250`, `checkpoint_retention: 3`).

---

## 2. Complete Before / After Comparison (`Exp-0` vs. Live `Exp-1a`)

Baseline Exp-0 figures are sourced from [EXP0_DATASET_TELEMETRY.md](../exp0/EXP0_DATASET_TELEMETRY.md) and live `exp1a_dataset_validation.json` comparisons against `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_data/`.

### 2.1 Manifest, Hashes & Determinism

| Metric | Exp-0 (`--grounded-fraction 0.20`) | Exp-1a (`--grounded-fraction 0.0`, Live) | Delta / Status |
| :--- | :--- | :--- | :--- |
| **Tokenizer SHA-256** | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | **Exact match** |
| **Corpus Manifest Hash (`sft_train.jsonl` SHA-256)** | `6f8f74c18d7095b72fb7f0181adb68e1a97324dd6c66bafe4cc0bc010942bd42` | `1127a7720367c46bf24240b670c6c879eabeb0b9a69f3e27226ed0c121f5c52e` | **Updated** (reflects prompt-only removal of `Context:` on `1,870` train rows) |
| **Manifest `counts`** | `smoltalk: 12000`, `gsm8k: 6883`, `stem_replay: 1200` | `smoltalk: 12000`, `gsm8k: 6883`, `stem_replay: 1200` | **Exact match** (`20,083` total kept) |
| **`grounded_examples`** | `1,997` (`1,870` train + `127` val) | `0` (`0` train + `0` val) | **`-1,997`** (`100%` grounding removed) |
| **`overlong_skipped` / `decontaminated_dropped`** | `38` / `0` | `38` / `0` | **Exact match** (`0` rows recovered or newly dropped) |
| **Second-Run Determinism (`RUN_DETERMINISM_CHECK=true`)** | Baseline artifact | `train_sha256_match: true`, `val_sha256_match: true` | **Byte-identical** across independent rebuild |

### 2.2 Train Split (`sft_train.jsonl` — `19,122` Rows)

| Metric | Exp-0 (`0.20`) | Exp-1a (`0.0`, Live) | Delta / Parity |
| :--- | :---: | :---: | :--- |
| **Total rows (`sft_train.jsonl`)** | `19,122` | `19,122` | **Exact (`0` change)** |
| **`smoltalk` rows / % of train rows** | `11,384` (`59.53%`) | `11,384` (`59.5335%`) | **Exact** (`1,870` grounded converted + `9,514` ungrounded unchanged) |
| — Grounded (`Context:...`) `smoltalk` rows | `1,870` (`9.78%`) | `0` (`0.00%`) | **`-1,870`** (all converted to `Question: ...\nAnswer:`) |
| — Ungrounded `smoltalk` rows | `9,514` (`49.75%`) | `11,384` (`59.5335%`) | **`+1,870`** converted; `9,514` byte-identical |
| **`gsm8k` rows / % of train rows** | `6,538` (`34.19%`) | `6,538` (`34.191%`) | **Exact** (`6,538` 1:1 identical) |
| **`stem_replay` rows / % of train rows** | `1,200` (`6.28%`) | `1,200` (`6.2755%`) | **Exact** (`1,200` 1:1 identical) |
| **Supervised tokens (`targets != -100`) total** | `3,370,432` | `3,370,432` | **Exact (`0` change)** |
| — `smoltalk` supervised tokens / % | `2,595,125` (`77.00%` = `2,182,374` + `412,751`) | `2,595,125` (`76.9968%`) | **Exact** (`412,751` former-grounded tokens retained without `Context:`) |
| — `gsm8k` supervised tokens / % | `559,990` (`16.61%`) | `559,990` (`16.6148%`) | **Exact** |
| — `stem_replay` supervised tokens / % | `215,317` (`6.39%`) | `215,317` (`6.3884%`) | **Exact** |
| **Prompt tokens (masked `-100`)** | `1,214,922` | `1,036,931` | **`-177,991`** masked prompt tokens removed |
| **`SFTDataset` loader drops (`overlong` / `short`)** | `0` / `0` | `0` / `0` | **Exact** |

### 2.3 Validation Split (`sft_val.jsonl` — `961` Rows)

| Metric | Exp-0 (`0.20`) | Exp-1a (`0.0`, Live) | Delta / Parity |
| :--- | :---: | :---: | :--- |
| **Total rows (`sft_val.jsonl`)** | `961` | `961` | **Exact (`0` change)** |
| **`smoltalk` rows / % of val rows** | `616` (`64.10%`) | `616` (`64.0999%`) | **Exact** (`127` grounded converted + `489` ungrounded unchanged) |
| — Grounded (`Context:...`) `smoltalk` rows | `127` (`13.22%`) | `0` (`0.00%`) | **`-127`** (all converted to `Question: ...\nAnswer:`) |
| — Ungrounded `smoltalk` rows | `489` (`50.88%`) | `616` (`64.0999%`) | **`+127`** converted; `489` byte-identical |
| **`gsm8k` rows / % of val rows** | `345` (`35.90%`) | `345` (`35.9001%`) | **Exact** (`345` 1:1 identical) |
| **`stem_replay` rows / % of val rows** | `0` (`0%`) | `0` (`0%`) | **Exact** (`stem_replay` is train-only) |
| **Supervised tokens (`targets != -100`) total** | `170,617` | `170,617` | **Exact (`0` change)** |
| — `smoltalk` supervised tokens / % | `140,904` (`82.58%` = `112,569` + `28,335`) | `140,904` (`82.585%`) | **Exact** (`28,335` former-grounded tokens retained without `Context:`) |
| — `gsm8k` supervised tokens / % | `29,713` (`17.42%`) | `29,713` (`17.415%`) | **Exact** |
| **Prompt tokens (masked `-100`)** | `66,827` | `54,440` | **`-12,387`** masked prompt tokens removed |
| **`SFTDataset` loader drops (`overlong` / `short`)** | `0` / `0` | `0` / `0` | **Exact** |

---

## 3. Parity & Integrity Verification Checklist

- [x] **Grounded Context Removal & QA Preservation (`1,997` rows):** All `1,870` train and `127` val rows previously prefixed with `"Context:"` converted to `"Question: ...\nAnswer:"` with exact matching question suffix, `response`, `source`, and split assignment (`grounded_examples == 0`).
- [x] **100% Non-Grounded Row, Ordering & Content Parity (`18,086` rows):** Every ungrounded `smoltalk` row (`9,514` train + `489` val = `10,003`), every `gsm8k` row (`6,538` train + `345` val = `6,883`), and every `stem_replay` row (`1,200` train + `0` val = `1,200`) matched Exp-0 1:1 in row order, `prompt`, `response`, and `source` (`1,870 + 9,514 + 6,538 + 1,200 = 19,122` train; `127 + 489 + 345 = 961` val).
- [x] **Token Budget & `SFTDataset` Integrity:** `SFTDataset` loaded all `19,122` train and `961` val rows with `dropped_overlong = 0` and `skipped_short = 0`; active supervised token totals (`3,370,432` train, `170,617` val) and source shares matched Exp-0 identically.
- [x] **Hashes & Full Rebuild Determinism:** Confirmed `tokenizer_sha256` (`ae748482...`), new `corpus_manifest_hash` (`1127a772...`), and `RUN_DETERMINISM_CHECK=true` second-rebuild parity (`train_sha256_match = true`, `val_sha256_match = true`).

---

## 4. Discrepancies & Minor Findings

- **Dataset Discrepancies:** **None.** Every live metric matches the code-derived expectations in [EXP1A_READINESS_REVIEW.md](EXP1A_READINESS_REVIEW.md) exactly.
- **Unicode Line-Separator Note in Initial Colab Script Check:** An initial validation-script pass encountered `JSONDecodeError` on `sft_val.jsonl` solely because Python's `str.splitlines()` splits on Unicode `\u2028`/`\u2029` characters embedded inside JSON string fields, whereas `SFTDataset` ([nexus/data/sft.py](../../../nexus/data/sft.py#L422-L427)) and `_load_jsonl` iterate via line-buffered file reading (`for line in f:`), confirming `sft_val.jsonl` is completely valid JSONL.
- **Gradient Token Exposure Implication:** Removing `Context:` prefixes reduced masked `-100` prompt tokens by `190,378` total (`177,991` train + `12,387` val) while keeping `targets != -100` supervised answer tokens `100%` unchanged. Consequently, `smoltalk` still contributes `76.9968%` (`2,595,125 / 3,370,432`) of train gradient updates, isolating the effect of removing grounded context poisoning (`0%` `Context:` rows vs. `16.64%` in Exp-0) without altering answer distribution.

---

## 5. Hard Stop Gate — Awaiting Explicit User Approval

- **Current Status:** **STOPPED after dataset preparation and validation.** `training_launched: false` and `/content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run` remains empty.
- **Action Awaiting Explicit Approval:** Launch Exp-1a training and non-overwriting evaluation on Google Colab using the validated `exp1a_no_ground_manifest.json` and unchanged [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml) + [training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml) initialized from Stage-1 `best_val.pt`:
  1. `python scripts/run_training.py train --model-config configs/model_nexus_20m.yaml --train-config configs/training_20m_sft_v3.yaml --manifest /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_manifest.json --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json --output-dir /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run --init-from /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt`
  2. Non-overwriting evaluation via [run_training.py](../../../scripts/run_training.py) (`evaluate` -> `/content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run/eval_report.json`) and [run_diagnostic_benchmark.py](../../../STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py) (`--mode evaluate-checkpoint` at `repetition_penalty=1.0` and `1.12` -> `/content/drive/MyDrive/nexus-llm-runs/exp1a_live_results/raw_exp1a_rep*.json`).
