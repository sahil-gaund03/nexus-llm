# Exp-1a Readiness & Git Publishing Review (`EXP1A_READINESS_REVIEW.md`)

**Audit Scope:** Read-only verification of (A) Git working tree / publishing scope and (B) Exp-1a (`--grounded-fraction 0.0`) dataset, training config, and non-overwriting Colab execution readiness.

## Executive Decision

| Gate | Status | Basis |
| :--- | :---: | :--- |
| **Part A — Git Publishing Readiness** | **PASS (Clean Index; NO-OP if pushed now)** | `0` staged files, `0` local commits ahead of `origin/main`, `git diff --cached --check` clean, and `0` secrets across the `5` unstaged `EXP0_BASELINE_RESULTS/` files. Publishing live Exp-0 updates requires explicitly staging & committing those `5` files first. |
| **Part B — Exp-1a Execution Readiness** | **PASS (Under Standalone Non-Overwriting Colab Cells)** | `--grounded-fraction 0.0` cleanly disables `BM25PassageRetriever` grounding without altering row selection, splitting, ordering, `overlong_skipped` (`38`), or `configs/training_20m_sft_v3.yaml`, provided Colab Cell Groups 5+ in `notebooks/nexus_colab_training.ipynb` are bypassed in favor of dedicated `exp1a_no_ground_*` / `exp1a_live_results/` paths. |

---

## Part A: Git Publishing Review

### 1. Branch, Tracking & Commit Status
- **Branch / Remote:** `main` tracking `origin/main` (`https://github.com/sahil-gaund03/nexus-llm.git`) at commit `10b4bbc` (`Add Milestone 6A read-only audit reports and Exp-0 baseline setup`).
- **Commits Ahead of `origin/main`:** `0` (`git log --oneline origin/main..HEAD` is empty; `git rev-list --left-right --count origin/main...HEAD` = `0\t0`).
- **Working Tree (`git status -uall`):** `0` staged files, `0` untracked files, `5` unstaged modified files.

### 2. Staged vs. Unstaged Diffs & Formatting Checks
- **Staged (`git diff --cached --stat`, `git diff --cached`):** Empty (`0` files).
- **Staged Check (`git diff --cached --check`):** Empty output, exit code `0`.
- **Unstaged (`git diff --stat`, `304 insertions(+), 164 deletions(-)` across `5` files):**
  - `EXP0_BASELINE_RESULTS/EXP0_BASELINE_REPORT.md` (`55 +/-`)
  - `EXP0_BASELINE_RESULTS/EXP0_COMPARISON.md` (`44 +/-`)
  - `EXP0_BASELINE_RESULTS/EXP0_DATASET_TELEMETRY.md` (`31 +/-`)
  - `EXP0_BASELINE_RESULTS/EXP0_STAGE1_RESULTS.json` (`169 +/-`)
  - `EXP0_BASELINE_RESULTS/EXP0_STAGE3_RESULTS.json` (`169 +/-`)
- **Unstaged Change Summary:** Updates Exp-0 baseline artifacts from local-Windows `BLOCKED` placeholders to `COMPLETED` Google Colab (`Tesla T4`, `/content/drive/MyDrive/nexus-llm-runs/exp0_live_results/`) measurements (`stage6a_v2`, `gsm8k_test[:100]`, and `drive_dataset_telemetry.json`). Both JSON files parse cleanly via `json.load`.
- **Unstaged Check (`git diff --check`):** Exits `2` on `4` Markdown trailing-whitespace lines (`EXP0_BASELINE_REPORT.md:3-4`, `EXP0_COMPARISON.md:3`, `EXP0_DATASET_TELEMETRY.md:3`), alongside Git LF-to-CRLF working-copy notices across all `5` files.

### 3. Secret & Sensitive-Path Scan
- **Staged Files:** `0` files staged.
- **Unstaged `EXP0_BASELINE_RESULTS/` Files:** **Clean** — `0` API keys, tokens, passwords, credentials, private keys, email addresses, or local user-home paths (`C:\Users\`, `/home/`, `/Users/`). Regex hits are limited to benign domain identifiers (`tokenizer`, `max_new_tokens`, `tokenizer_sha256`).
- **Minor Path Hygiene Note (Non-Secret):** `EXP0_BASELINE_REPORT.md:19` contains `4` local Windows `file:///d:/NEXUS-LLM/EXP0_BASELINE_RESULTS/...` markdown links (plus `d:\NEXUS-LLM` on `L19, L49` and Colab Drive paths `/content/drive/MyDrive/nexus-llm-runs/...`).

### 4. Exact Push Scope
- **Pushing right now (`git push origin main`):** **`0` commits and `0` files** (`Everything up-to-date`). None of the `5` live Exp-0 updates would be pushed.
- **If staging & committing the `5` modified files first:** Exactly those `5` `EXP0_BASELINE_RESULTS/` files in `1` new commit would be pushed. (Optional cleanup before committing: trim the `4` trailing-whitespace lines and convert the `4` `file:///d:/NEXUS-LLM/...` links on `EXP0_BASELINE_REPORT.md:19` to relative links.)

---

## Part B: Exp-1a Readiness Audit (`--grounded-fraction 0.0`)

### 1. Resolution of `1,997` vs. `1,870` Grounded Counts
There is **no discrepancy**; the two numbers measure different scopes:
- **Combined (`train + val`) = `1,997`:** In `nexus/data/sft.py:264, 273-286, 373`, `grounded_count` increments *before* `assign_split(text_digest(q_key).hex(), seed=seed, val_fraction=val_fraction)` routes each row to `sft_val.jsonl` or `sft_train.jsonl`, and writes the combined sum to `manifest["grounded_examples"]`. This `1,997` (`16.64%` of `12,000` `smoltalk`) is logged in `experiments/logs/nexus_20m_stem_sft_v3_report.json:20` and `EXP0_DATASET_TELEMETRY.md:21`.
- **Train-only vs. Val-only = `1,870 + 127`:** Live Drive JSONL telemetry (`EXP0_DATASET_TELEMETRY.md:50-51`, `EXP0_BASELINE_REPORT.md:33`) inspected splits separately and observed **`1,870`** grounded rows in `sft_train.jsonl` (`412,751` supervised tokens) plus **`127`** grounded rows in `sft_val.jsonl` (`28,335` supervised tokens), summing to **`1,997`**.

### 2. CLI & Pipeline Mechanics of `--grounded-fraction 0.0`
- `scripts/prepare_sft.py:22, 50`: Defines `--grounded-fraction` (`type=float`, default `0.20`) and forwards `grounded_fraction=args.grounded_fraction` to `build_sft_corpus(...)`.
- `nexus/data/sft.py:178`: `build_sft_corpus(..., grounded_fraction: float = 0.20)`.
- `nexus/data/sft.py:191-193`: `if replay_jsonl is not None and Path(replay_jsonl).is_file() and grounded_fraction > 0.0:` skips `BM25PassageRetriever.from_jsonl(replay_jsonl, max_docs=15_000)`, leaving `retriever = None`.
- `nexus/data/sft.py:251-265`: `if kind == "smoltalk" and retriever is not None and rng.random() < grounded_fraction:` short-circuits immediately on `retriever is None`, keeping `prompt` as `format_sft_prompt(q_key)` (`"Question: {q_key}\nAnswer:"`) and leaving `grounded_count = 0`.

### 3. Line-by-Line Side-Effect Audit (`0.0` vs. `0.20`)
- **BM25 Loading (`nexus/data/sft.py:191-193`, `nexus/retrieval.py:118-140`):** `BM25PassageRetriever.from_jsonl` reads `replay_jsonl` read-only and uses no RNG; skipping it saves memory/CPU with zero state side effects.
- **RNG & Stream Shuffling (`nexus/data/sft.py:143, 202, 211-225, 254`):** `_stream_hf_records` creates its own independent `random.Random(seed)` for `smoltalk` (`shuffle_buffer_size=500, seed=42`) and `None` for `gsm8k` (`shuffle_buffer_size=0`). `build_sft_corpus`'s `rng = random.Random(seed)` (`line 202`) is used **only** at `line 254` (`rng.random()`); skipping it has zero effect on stream order, `assign_split`, or `stem_replay`.
- **Overlong Dropping (`nexus/data/sft.py:259-270, 315-317, 431-434`):** Under `0.20`, `lines 259-262` checked `len(encode_fn(candidate_prompt)) + len(encode_fn(response)) + 1 <= max_total_tokens` (`513`) *before* replacing `prompt` with `candidate_prompt`. Grounding therefore never caused any row to exceed `513` tokens and get skipped at `lines 268-270`. The `38` `overlong_skipped` rows (`nexus_20m_stem_sft_v3_report.json:20`) were already `> 513` ungrounded and remain skipped identically (`0` recovered rows).
- **Decontamination, Deduplication, Splitting & Ordering (`nexus/data/sft.py:239-290, 299-328`):** `extract_qa_pair`, `_is_decontaminated(q_key, eval_ref)`, `prompt_dedup.is_duplicate(q_key)`, `assign_split(text_digest(q_key).hex(), ...)`, and `stem_replay` (`prompt_dedup.is_duplicate(snippet)`) operate strictly on `q_key` or `snippet`, never on `prompt`. Assuming unchanged upstream HF streams (`HuggingFaceTB/smoltalk` `smol-magpie-ultra`, `openai/gsm8k` `main`), kept row IDs, ordering, split assignment, `response`, and `source` remain identical; only `"prompt"` changes on the `1,997` previously grounded rows.

### 4. Before / After Dataset Comparison (`Exp-0` Measured vs. `Exp-1a` Code-Derived Expectation)
*(Exp-1a values assume identical upstream HF streams, `stem_v3_main_data/splits/train.jsonl`, and `tokenizer.json` `ae748482...`; verify against live post-build manifest and JSONL checks on Colab.)*

| Metric / Split | Exp-0 (`--grounded-fraction 0.20`, Measured) | Exp-1a (`--grounded-fraction 0.0`, Code-Derived) | Status / Mechanism |
| :--- | :---: | :---: | :--- |
| **Train / Val / Total kept rows** | `19,122` / `961` / `20,083` | `19,122` / `961` / `20,083` | **Exact** (`overlong_skipped=38`, `0` recovered, `decontaminated=0`) |
| **`smoltalk` kept (train / val)** | `12,000` (`11,384` [`59.53%`] / `616` [`64.10%`]) | `12,000` (`11,384` [`59.53%`] / `616` [`64.10%`]) | **Exact** |
| — `smoltalk_grounded` rows (train / val) | `1,997` (`1,870` [`9.78%`] / `127` [`13.22%`]) | `0` (`0` / `0`) | **Changed** (`-1,870` train, `-127` val) |
| — `smoltalk_ungrounded` rows (train / val) | `10,003` (`9,514` [`49.75%`] / `489` [`50.88%`]) | `12,000` (`11,384` [`59.53%`] / `616` [`64.10%`]) | **Changed** (`+1,870` train, `+127` val revert to `Question:`) |
| **`gsm8k` kept (train / val)** | `6,883` (`6,538` [`34.19%`] / `345` [`35.90%`]) | `6,883` (`6,538` [`34.19%`] / `345` [`35.90%`]) | **Exact** |
| **`stem_replay` kept (train / val)** | `1,200` (`1,200` [`6.28%`] / `0`) | `1,200` (`1,200` [`6.28%`] / `0`) | **Exact** (`sft.py:299-328` train-only) |
| **Train supervised tokens (`targets != -100`)** | **`3,370,432`** | **`3,370,432`** | **Exact total** (`SFTDataset` masks `prompt` at `sft.py:451-452`; `response` unchanged) |
| — `smoltalk_ungrounded` / `smoltalk_grounded` train tok | `2,182,374` (`64.75%`) / `412,751` (`12.25%`) | `2,595,125` (`77.00%`) / `0` (`0.00%`) | **Transferred** (`412,751` tok lose `Context:`; `smoltalk` share stays `77.00%`) |
| — `gsm8k` / `stem_replay` train tok | `559,990` (`16.61%`) / `215,317` (`6.39%`) | `559,990` (`16.61%`) / `215,317` (`6.39%`) | **Exact** |
| **Val supervised tokens (`targets != -100`)** | **`170,617`** | **`170,617`** | **Exact total** |
| — `smoltalk_ungrounded` / `smoltalk_grounded` val tok | `112,569` (`65.98%`) / `28,335` (`16.61%`) | `140,904` (`82.58%`) / `0` (`0.00%`) | **Transferred** (`28,335` tok lose `Context:`; `smoltalk` share stays `82.58%`) |
| — `gsm8k` val tok | `29,713` (`17.42%`) | `29,713` (`17.42%`) | **Exact** |
| **Masked prompt vs. pad tokens (`-100`)** | Baseline (`Context:` on `1,997` rows) | **Prompt `-100` reduced; pad `-100` rises** | **Changed** (shorter prompts on `1,997` rows; active token count unchanged) |
| **`corpus_manifest_hash` (`sft.py:380`)** | `6f8f74c18d7095b72fb7f0181adb68e1a97324dd6c66bafe4cc0bc010942bd42` | **New SHA-256 (`!= 6f8f74c1...`)** | **Changed** (`sha256_file(sft_train.jsonl)` changes as `1,870` prompts shrink) |

### 5. Training Config Verification
`configs/training_20m_sft_v3.yaml` is verified **unchanged** (`git diff HEAD -- configs/training_20m_sft_v3.yaml` empty):
- `run_name: nexus-20m-stem-sft-v3`, `seed: 42`, `device: auto`, `precision: fp16`, `batch_size: 32`, `gradient_accumulation_steps: 1`, `max_steps: 2000`, `learning_rate: 0.00012`, `min_learning_rate: 0.000012`, `weight_decay: 0.05`, `warmup_steps: 100`, `grad_clip: 1.0`, `log_interval: 50`, `eval_interval: 250`, `checkpoint_interval: 250`, `checkpoint_retention: 3`.

### 6. Non-Overwriting Colab Execution Instructions & Expected Checks
> **Notebook Guardrail (`notebooks/nexus_colab_training.ipynb:515-524, 603-604`):** Cell Group 9 has no `exp1a` branch (`stem_v3_20m_sft_v3` writes to `stem_v3_sft_v3_*` / `nexus_20m_sft_v3_run` and hardcodes `--grounded-fraction 0.20`). Run **Cell Groups 1–4 only** (Drive mount, repo checkout, dependencies), then execute dedicated standalone Colab cells writing strictly to `exp1a_no_ground_*` and `exp1a_live_results/`:

1. **Pre-Flight Read-Only Checks:**
   - Assert input files exist:
     - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer_config.json`
     - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` (SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`)
     - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_data/splits/train.jsonl`
     - `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt`
   - Assert dedicated targets (`exp1a_no_ground_data`, `exp1a_no_ground_manifest.json`, `exp1a_no_ground_run`, `exp1a_live_results`) do not alias `stem_v3_sft_v3_*`, `nexus_20m_sft_v3_run`, or `exp0_live_results`.
2. **Build Exp-1a Dataset (`--grounded-fraction 0.0`):**
   ```bash
   python scripts/prepare_sft.py \
     --output-dir /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_data \
     --manifest-path /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_manifest.json \
     --tokenizer-config /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer_config.json \
     --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
     --replay-jsonl /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_data/splits/train.jsonl \
     --smoltalk-target 12000 --gsm8k-target 7000 --replay-target 1200 \
     --context-length 512 --grounded-fraction 0.0 --seed 42 --val-fraction 0.05
   ```
   - **Expected Checks:** `grounded_examples == 0`; `0` rows starting with `"Context:"` in `sft_train.jsonl` / `sft_val.jsonl`; `counts == {"smoltalk": 12000, "gsm8k": 6883, "stem_replay": 1200}`; `train_examples == 19122`, `val_examples == 961`; `overlong_skipped == 38`; `decontaminated_dropped == 0`; `tokenizer_sha256 == "ae748482..."`; `corpus_manifest_hash != "6f8f74c18d7095b72fb7f0181adb68e1a97324dd6c66bafe4cc0bc010942bd42"`.
3. **Train Exp-1a (from Stage-1 `best_val.pt`, unchanged `training_20m_sft_v3.yaml`):**
   ```bash
   python scripts/run_training.py train \
     --model-config configs/model_nexus_20m.yaml \
     --train-config configs/training_20m_sft_v3.yaml \
     --manifest /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_manifest.json \
     --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
     --output-dir /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run \
     --init-from /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt
   ```
   - **Expected Checks:** `global_step == 2000`, `parameter_count == 17465088`, `tokenizer_sha256 == "ae748482..."`, and `dataset_manifest_hash` matches the new `corpus_manifest_hash`.
4. **Evaluate Exp-1a (Non-Overwriting):**
   - Standard eval (`scripts/run_training.py evaluate`): write to `--report-out /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run/eval_report.json` against `--checkpoint /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run/checkpoints/best_val.pt`, `--manifest /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_manifest.json`, `--tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json`, `--stage1-manifest /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_manifest.json`, `--stage1-shards-dir /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_data/shards`, `--retrieval-jsonl /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_data/splits/train.jsonl`, `--gsm8k-max-samples 100 --max-new-tokens 192 --temperature 0.6 --top-k 25 --repetition-penalty 1.12 --penalty-scope generated`.
   - Diagnostic `stage6a_v2` eval (`STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py --mode evaluate-checkpoint`): run against `--checkpoint /content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run/checkpoints/best_val.pt --model-config configs/model_nexus_20m.yaml --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json --temperature 0.0 --max-new-tokens 192 --repetition-penalty 1.0 --penalty-scope generated --seed 42 --out /content/drive/MyDrive/nexus-llm-runs/exp1a_live_results/raw_exp1a_rep1.0.json` (and repeat at `--repetition-penalty 1.12` to `raw_exp1a_rep1.12.json`).

---

## Unresolved Issues & Risks

1. **Upstream Hugging Face Stream Invariance:** `prepare_sft.py` re-streams `HuggingFaceTB/smoltalk` and `openai/gsm8k` from HF Hub; any upstream dataset edit since 2026-12-10 would shift counts (verify immediately via post-build manifest checks before launching training).
2. **Silent Skip Hazards in `prepare_sft.py`:** Omitting or passing a missing `--replay-jsonl` path silently skips `stem_replay` (`nexus/data/sft.py:299`), and a missing `--tokenizer-json` silently sets `encode_fn = None` (`scripts/prepare_sft.py:35`), disabling overlong filtering. Pre-flight Drive assertions are mandatory.
3. **Colab Notebook Overwrite Risk:** Running `notebooks/nexus_colab_training.ipynb` Cell Group 9 with `EXPERIMENT="stem_v3_20m_sft_v3"` would reuse `stem_v3_sft_v3_*` / `nexus_20m_sft_v3_run` and hardcode `--grounded-fraction 0.20` (`lines 515-524, 603-604`). Use standalone Colab cells only.
4. **Exp-1a Evaluation Sensitivity:** Because `83.39%` (`142,282 / 170,617`) of Exp-0 `sft_val` supervised tokens were already ungrounded and `smoltalk` remains `77.00%` of train supervised tokens, `sft_val` loss may move minimally; judge Exp-1a strictly on `stage6a_v2` (Mode A & Mode B at `rep_penalty=1.0`/`1.12`), hardened `gsm8k_test`, and `stage1_retention` perplexity.
5. **Uncommitted Exp-0 Baseline Files:** The `5` modified `EXP0_BASELINE_RESULTS/` files remain unstaged locally (`4` Markdown trailing-whitespace lines flagged by `git diff --check`) and are excluded from `git push` until staged and committed.
