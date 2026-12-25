# NEXUS-LLM — Controlled Experiment Closure & Comparison Report (`Exp-1a` vs. `Exp-1b` vs. `Exp-1c v2`)

- **Final Verdict:** **`Exp-1b` remains the strongest balanced SFT baseline overall (`science: 0.3611`, `gsm8k_test[:100]: 2/100`), while `Exp-1c v2` improved closed-book math structure and step templates (`Mode A math: 0.1528 -> 0.3333` at `rep=1.0`, `0.2083 -> 0.3750` at `rep=1.12`) without solving exact arithmetic (`0/5` held-out math, `0/100` `gsm8k_test`) and regressed closed-book science (`0.3611 -> 0.1389`).**
- **Execution Status:** Closure audit complete under strict read-only preservation rules. Zero training launched; zero checkpoints, datasets, tokenizer files, model configs, or Git history modified, committed, or pushed (`Stage-1` SHA-256 verified unchanged at `13af876abc1089b793c59165e245479fd6c01fd494db11d80ddb8610777545cd`).
- **Phase 2 Schema Repair Included:** Fixed `KeyError: 'completion'` root cause in [run_diagnostic_benchmark.py](../../STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py) via schema-safe `extract_item_completion_text` and `summarize_benchmark_report` (`completion_preview` + fallback handling) with regression test [test_diagnostic_benchmark_reporting.py](../../tests/test_diagnostic_benchmark_reporting.py).

---

## 1. Executive Summary

Three single-variable Stage-3 SFT ablations of `nexus-20m` (`17,465,088` params) were initialized identically from Stage-1 `best_val.pt` (`step=18000`) under unchanged [model_nexus_20m.yaml](../../configs/model_nexus_20m.yaml) and [training_20m_sft_v3.yaml](../../configs/training_20m_sft_v3.yaml):
- **`Exp-1a` (`--grounded-fraction 0.0`):** Removed unverified post-hoc BM25 `Context:` poisoning (`76.9968%` uncurated `smoltalk` train tokens). Unlocked verified-context Mode B reading comprehension (`0.1173 -> 0.3457` at `rep=1.12`), raised `Mode A rep=1.12` EOS rate (`0.6667`), and scored `2/100` on `gsm8k_test[:100]`.
- **`Exp-1b` (`+SmolTalk curation, <=50% token cap, canonical dedup, question-only decontam`):** Cut `smoltalk` train tokens to `49.6538%`. Raised closed-book `Mode A correctness` (`0.0741 -> 0.0895` at `1.0`, `0.1235 -> 0.1636` at `1.12`), boosted closed-book `science` (`0.1389 -> 0.3611` at `1.12`), and held `2/100` on `gsm8k_test[:100]`, at the cost of `smoltalk` val PPL drift (`4.36 -> 7.38`) across `~5.65` example passes over `11,329` rows.
- **`Exp-1c v2` (`+solitary calc preservation w/ currency fix + 3,000 disjoint math drills`):** Reduced `smoltalk` train share to `46.2049%` (`gsm8k=33.9218%`, `math_drills=6.9094%`, `stem_replay=12.9638%`). Improved `Mode A math` step structure/relevance (`0.3333` at `1.0`; `0.3750` correctness, `0.8889` relevance, `0.8333` EOS, `0.1565` repeat at `1.12`), tied `Exp-1b` overall `Mode A rep=1.12` correctness (`0.1636`), and lowered `Mode A rep=1.12` repetition to its best level (`0.3749`). However, **`Exp-1c v2` scored `0/5` hardened math exact-match and `0/100` `gsm8k_test[:100]`**, regressed closed-book `science` (`0.3611 -> 0.1389`), and exhibited `\n\nFinal Answer:` format bleed into instruction following (`inst_01`).

*(Crucial nuance established by item-level inspection: ALL `4` solved GSM8K items across `Exp-1a` [`idx=20, 52`] and `Exp-1b` [`idx=31, 52`] were accidental echo/guess coincidences such as `15 x 15 = 15` or guessing `80` with no math — meaning true multi-step arithmetic reasoning stands at `0/100` across all three runs.)*

---

## 2. Experiment Lineage & Verified Checkpoint SHA-256 Hashes

All four checkpoints were downloaded read-only from Google Drive (`nexus-llm-runs`), hashed locally with SHA-256, loaded into `NexusTransformer`, and verified bit-for-bit against their internal metadata payloads:

| Experiment | Drive Checkpoint Path | Binary SHA-256 | Historical Digest Status | `global_step` | `parameter_count` | Init Lineage |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Stage-1** | `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` | `13af876abc1089b793c59165e245479fd6c01fd494db11d80ddb8610777545cd` | **Matches** recorded pre-run Stage-1 hash verbatim | `18000` | `17,465,088` | Random init |
| **Exp-1a** | `/content/drive/MyDrive/nexus-llm-runs/exp1a_no_ground_run/checkpoints/best_val.pt` | `8a707ad9f0b362b6871cfbf45b550484e458e04d0c8c133b5dac39ba0d3104cd` | Current hash recorded (historical `.pt` digest unrecorded locally) | `2000` | `17,465,088` | Stage-1 (`13af876a...`) |
| **Exp-1b** | `/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_run/checkpoints/best_val.pt` | `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872` | Current hash recorded (historical `.pt` digest unrecorded locally) | `2000` | `17,465,088` | Stage-1 (`13af876a...`) |
| **Exp-1c v2** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run/checkpoints/best_val.pt` | `fb92dfa0c0979865c04973134c1f6933d3f1b12c1e18ef9d7dad6c0335fcdb87` | Current hash recorded (first local `.pt` digest) | `2000` | `17,465,088` | Stage-1 (`13af876a...`) |

---

## 3. Dataset & Tokenizer Verification

Shared `tokenizer.json` downloaded from `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` verified SHA-256 = **`ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`** across disk, all manifests, and all four `.pt` payloads.

| Experiment | Git Commit | `dataset_manifest_hash` (`sft_train.jsonl` SHA-256) | `grounded_examples` | Train Rows | Train Sup. Tokens (`smoltalk` / `gsm8k` / `math_drills` / `stem_replay`) | Val Rows |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: |
| **Exp-1a** | `393ac12` | `1127a7720367c46bf24240b670c6c879eabeb0b9a69f3e27226ed0c121f5c52e` | `0` | `19,122` | `3,370,432` (`77.00%` / `16.61%` / `0%` / `6.39%`) | `961` |
| **Exp-1b** | `e6c1bf1` | `abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3` | `0` | `11,329` | `1,545,540` (`49.65%` / `36.41%` / `0%` / `13.93%`) | `515` |
| **Exp-1c v2** | `38bbc9e` | `92e9202ebc4ec03d9f62ecd4a8ed824ad75574abe815dddf830e7a2f76dfe4f8` | `0` | `14,193` | `1,660,904` (`46.20%` / `33.92%` / `6.91%` / `12.96%`) | `651` |

*(All `Exp-1b` and `Exp-1c v2` counts match [EXP1B_DATASET_VALIDATION_REPORT.md](exp1b/EXP1B_DATASET_VALIDATION_REPORT.md) and [EXP1C_V2_DATASET_VALIDATION_REPORT.md](exp1c/EXP1C_V2_DATASET_VALIDATION_REPORT.md); `Exp-1c v2` `sft_val.jsonl` SHA-256 = `a26afa9c48cad8d3663c14b17b2d5c6559409aba7977cd86df417fc2da1b48e3`.)*

---

## 4. Training Metrics & Stage-1 Retention

> **Comparability Warning:** `sft_val` metrics below are evaluated on **each experiment's own validation split** (`961` vs `515` vs `651` rows) and are **non-comparable** across experiments as global quality indicators. Only `stage1_retention` (`2,750,464` identical Stage-1 validation tokens) is directly apples-to-apples here.

| Metric | `Exp-1a` | `Exp-1b` | `Exp-1c v2` |
| :--- | :---: | :---: | :---: |
| Runtime (`Tesla T4`, `fp16`) | `745.262s` | `728.403s` | `779.917s` |
| `last_train_loss` / `ema50` | `1.6812` / `1.5572` | `1.6333` / `1.6291` | `1.5815` / `1.5876` |
| `best_val_loss` (`step=2000` for all 3) | `1.4752` (`4.3721` ppl) *[own val]* | `1.7529` (`5.7712` ppl) *[own val]* | `1.6536` (`5.2258` ppl) *[own val]* |
| — `smoltalk` val loss / PPL | `1.4715` / `4.3556` (`616` ex) | `1.9983` / `7.3763` (`196` ex) | `2.0104` / `7.4665` (`196` ex) |
| — `gsm8k` val loss / PPL | `1.4932` / `4.4511` (`345` ex) | `1.3713` / `3.9406` (`319` ex) | `1.3873` / `4.0042` (`319` ex) |
| — `math_drills` val loss / PPL | — | — | `0.1829` / `1.2007` (`136` ex) |
| **`stage1_retention` (`2,750,464` tok, identical)** | **`3.4044` (`30.0948` ppl)** | `3.4655` (`31.9936` ppl) | `3.4708` (`32.1638` ppl) |

---

## 5. Controlled GSM8K Comparison (`gsm8k_test[:100]`)

Verified parity across all three saved `gsm8k` evaluation JSONs: **identical `100` question indices (`0..99`) and identical normalized `gold_hardened` targets (`1a == 1b == 1c_v2: True`)**, decoded identically (`T=0.0`, `rep=1.0`, `max_new_tokens=192`, `seed=42`).

| Metric | `Exp-1a` | `Exp-1b` | `Exp-1c v2` |
| :--- | :---: | :---: | :---: |
| **`exact_match_repo` / `exact_match_hardened`** | **`2/100` (`0.02`)** | **`2/100` (`0.02`)** | **`0/100` (`0.00`)** |
| **`eos_completion_rate`** | `0.65` | **`0.66`** | `0.60` |
| **`final_answer_marker_rate`** | `0.61` | **`0.66`** | `0.59` |
| **`repeat_4gram`** | `0.5840` | **`0.5078`** | `0.5431` |
| Failure taxonomy: `exact_match_correct` | `2` | `2` | `0` |
| — `repetition_loop_truncated` (`rep4 >= 0.25`, no EOS) | `35` | **`34`** | `40` |
| — `arithmetic_or_reasoning_error_with_final_marker` | `55` | `62` | `54` |
| — `wrong_number_no_equations` / `truncated_no_marker` | `4` / `4` | `2` / `0` | `5` / `1` |

- **Audit of the `2/100` hits in `Exp-1a` and `Exp-1b`:**
  - `Exp-1a idx=20` (`gold=15`): `"which is 15 liters / 3 = 15 liters"` (echoed `15`, skipped `Final Answer:`). `Exp-1c v2` gave `3`.
  - `Exp-1a idx=52` (`gold=15`): `"15 x 15 = 15"` loop; `Exp-1b idx=52` (`gold=15`): `"15 x 1/2 = 15"`. `Exp-1c v2` gave `15 x 1/4 = 15 ... 15 x 1/2 = 30`.
  - `Exp-1b idx=31` (`gold=80`): repeated question text then `"Final Answer: 80"` with zero computation. `Exp-1c v2` gave `Final Answer: 5`.
  - **Result:** All three checkpoints remain at **`0/100` genuine arithmetic solutions**.

---

## 6. Controlled Stage6A v2 Benchmark Comparison

Verified identical `27 + 27 + 6 = 60` item IDs and decoding configurations across all runs (`T=0.0`, `max_new_tokens=192`, `penalty_scope="generated"`, `seed=42`). Local CPU reproduction parity was verified bit-for-bit on `math_01` (`rep=1.12`) across all three downloaded checkpoints (`exact_match_with_drive_json=True` for `exp1a`, `exp1b`, and `exp1c_v2`). Repetition penalties `1.0` and `1.12` are reported strictly separately below.

### 6.1 Greedy Unpenalized (`repetition_penalty = 1.0`)

| Mode & Metric | `Exp-1a` | `Exp-1b` | `Exp-1c v2` |
| :--- | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27)** | | | |
| `correctness` / `relevance` | `0.0741` / `0.1580` | `0.0895` / **`0.2222`** | **`0.1111`** / `0.2099` |
| `surface_fluency` / `coherence` | **`0.3393`** / `0.3115` | `0.3157` / **`0.3157`** | `0.3081` / `0.3081` |
| `repeat_4gram` / `loop_rate` | **`0.6413` / `0.8889`** | `0.6459` / `1.0000` | `0.6727` / **`0.8889`** |
| `instruction_adherence` / `eos_completion_rate` | `0.2077` / `0.2963` | `0.2266` / **`0.3333`** | **`0.2927`** / `0.2963` |
| `exact_match_hardened` (5 math) / `instr_exact` (3) | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.0000` / `0.0000` |
| **Mode B (Verified Context, 27)** | | | |
| `correctness` / `relevance` | `0.2593` / `0.4296` | `0.2068` / `0.4049` | **`0.2623` / `0.5062`** |
| `repeat_4gram` / `eos_completion_rate` | **`0.6240`** / **`0.2222`** | `0.6442` / **`0.2222`** | `0.6311` / `0.1852` |
| **Continuation (6)** | | | |
| `correctness` / `eos_completion_rate` | `0.3333` / `0.3333` | **`0.4167`** / `0.5000` | `0.2500` / **`0.6667`** |

### 6.2 Repetition-Penalized Greedy (`repetition_penalty = 1.12`)

| Mode & Metric | `Exp-1a` | `Exp-1b` | `Exp-1c v2` |
| :--- | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27)** | | | |
| `correctness` / `relevance` | `0.1235` / `0.2568` | **`0.1636`** / `0.3210` | **`0.1636` / `0.3704`** |
| `surface_fluency` / `coherence` | **`0.5984`** / `0.4821` | `0.4878` / `0.4035` | `0.5836` / **`0.5568`** |
| `off_topic_fluency_rate` | `0.1852` | `0.1481` | **`0.0370`** |
| `repeat_4gram` / `loop_rate` | `0.3785` / **`0.7037`** | `0.4799` / `0.7778` | **`0.3749`** / `0.7407` |
| `instruction_adherence` / `eos_completion_rate` | `0.4183` / **`0.6667`** | `0.3911` / `0.3704` | **`0.4385`** / `0.4074` |
| `exact_match_hardened` (5 math) / `instr_exact` (3) | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.0000` / `0.0000` |
| **Mode B (Verified Context, 27)** | | | |
| `correctness` / `relevance` | `0.3457` / `0.6272` | **`0.3494`** / `0.5531` | `0.3426` / **`0.6469`** |
| `repeat_4gram` / `eos_completion_rate` | `0.4656` / `0.4074` | `0.3769` / `0.6296` | **`0.3570` / `0.6667`** |
| **Continuation (6)** | | | |
| `correctness` / `repeat_4gram` | **`0.6667`** / `0.2818` | `0.4167` / `0.2469` | `0.4167` / **`0.2383`** |

---

## 7. Per-Domain & Per-Question Breakdown

### 7.1 Mode A Per-Domain `correctness` (`rep=1.0` | `rep=1.12`)

| Domain | `Exp-1a` (`1.0` \| `1.12`) | `Exp-1b` (`1.0` \| `1.12`) | `Exp-1c v2` (`1.0` \| `1.12`) | Observed Trend |
| :--- | :---: | :---: | :---: | :--- |
| `computer_science` (`5`) | `0.1000` \| **`0.2000`** | `0.1000` \| `0.1000` | `0.1000` \| `0.1000` | Unchanged under `1c v2` |
| `general_knowledge` (`5`) | `0.0000` \| `0.0000` | `0.0000` \| `0.1000` | `0.0000` \| **`0.1667`** | Marginal GK uptick (`gk_03`) |
| `instruction_following` (`5`) | `0.0000` \| `0.0000` | `0.0000` \| `0.0000` | `0.0000` \| `0.0000` | `0/5` across all runs |
| `math` (`6`) | `0.2083` \| `0.2500` | `0.1528` \| `0.2083` | **`0.3333` \| `0.3750`** | Large concept/step-format jump (`0/5` exact numeric) |
| `science` (`6`) | `0.0417` \| `0.1389` | **`0.1667` \| `0.3611`** | `0.0833` \| `0.1389` | **Clear `Exp-1c v2` science regression vs `Exp-1b`** |

### 7.2 All `27` Mode A Items (`rep=1.12`) — `Exp-1a` / `Exp-1b` / `Exp-1c v2`

`corr` (`correctness`), `rel` (`relevance`), `eos` (`0/1`), `rep4` (`repeat_4gram`):

| Item | `corr` (`1a / 1b / 1c_v2`) | `rel` (`1a / 1b / 1c_v2`) | `eos` (`1a / 1b / 1c_v2`) | `rep4` (`1a / 1b / 1c_v2`) |
| :--- | :---: | :---: | :---: | :---: |
| `math_01` (`2x+5=15`) | `0.00 / 0.00 / 0.25` | `0.60 / 1.00 / 1.00` | `1 / 1 / 1` | `0.09 / 0.27 / 0.00` |
| `math_02` (`60 * 2.5`) | `0.00 / 0.00 / 0.25` | `0.67 / 0.67 / 1.00` | `1 / 1 / 1` | `0.40 / 0.26 / 0.00` |
| `math_03` (`GCD(12,18)`) | `0.25 / 0.25 / 0.50` | `0.33 / 0.33 / 1.00` | `0 / 0 / 1` | `0.38 / 0.53 / 0.23` |
| `math_04` (Pythagorean) | `1.00 / 1.00 / 1.00` | `1.00 / 1.00 / 1.00` | `0 / 0 / 0` | `0.28 / 0.45 / 0.37` |
| `math_05` (muffins) | `0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.33` | `1 / 1 / 1` | `0.20 / 0.07 / 0.07` |
| `math_06` (`25% of 80`) | `0.25 / 0.00 / 0.25` | `0.33 / 1.00 / 1.00` | `0 / 1 / 1` | `0.83 / 0.10 / 0.26` |
| `sci_01` (water cycle) | `0.00 / 0.00 / 0.00` | `0.00 / 0.33 / 0.33` | `1 / 1 / 0` | `0.57 / 0.50 / 0.34` |
| `sci_02` (ice floats) | `0.00 / 0.50 / 0.00` | `0.00 / 0.00 / 0.00` | `0 / 0 / 0` | `0.92 / 0.76 / 0.92` |
| `sci_03` (DNA role) | `0.33 / 0.67 / 0.33` | `0.33 / 0.33 / 0.33` | `0 / 0 / 0` | `0.32 / 0.41 / 0.16` |
| `sci_04` (dark closet) | `0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` | `1 / 0 / 0` | `0.44 / 0.48 / 0.53` |
| `sci_05` (photosynthesis) | `0.50 / 1.00 / 0.50` | `1.00 / 1.00 / 1.00` | `0 / 0 / 1` | `0.53 / 0.60 / 0.51` |
| `sci_06` (gravity) | `0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` | `1 / 1 / 1` | `0.53 / 0.20 / 0.37` |
| `cs_01..cs_05` (5 items) | `cs_03: 0.50/0/0; cs_04: 0.50/0.50/0.50` (others `0`) | avg `0.27 / 0.07 / 0.13` | `5/0/1` EOS | `0.31 / 0.68 / 0.49` |
| `gk_01..gk_05` (5 items) | `gk_03: 0/0/0.33; gk_05: 0/0.50/0.50` (others `0`) | avg `0.07 / 0.20 / 0.20` | `3/4/1` EOS | `0.48 / 0.42 / 0.42` |
| `inst_01..inst_05` (5 items) | `0.00 / 0.00 / 0.00` on all 5 | avg `0.20 / 0.33 / 0.27` | `4/0/2` EOS | `0.15 / 0.55 / 0.36` |

---

## 8. Qualitative Examples (`math_01`, Science & Format Bleed)

- **`math_01` (`Solve for x: 2x + 5 = 15.`, `T=0.0`, `rep=1.12`):**
  - **`Exp-1a`:** `"...rewrite the equation as 2(15) - 2(15) = 15... Remainder Theorem... value of x that satisfies the given conditions is 15."` (incoherent + wrong).
  - **`Exp-1b`:** `"...2x + 5 = 15 is a perfect square trinomial... x = (15/2)x / 2."` (algebraic salad + loop).
  - **`Exp-1c v2`:** `"Subtract 5 from both sides: 2x = 15 - 5 = 60. Divide both sides by 2: x = 60 / 2 = 20.\n\nFinal Answer: 20"` (perfect drill derivation syntax + `rep4=0.0` + clean EOS, wrong `15 - 5 = 60`, `60 / 2 = 20`).
- **`inst_01` (`List exactly 3 renewable energy sources...`, `Exp-1c v2` `rep=1.12`):**
  - `"List exactly 3 renewable energy sources as a bulleted list starting each line. This is because the bulleted list is 3-1=3 light sources.\n\nFinal Answer: 3"` (demonstrates `math_drills` template bleed onto non-math prompts).
- **`sci_02` (`Why does ice float on liquid water?`, `Exp-1c v2` `rep=1.12`):**
  - `"The ice float on liquid water is a type of ice-free ice-free ice-free..."` (`corr=0.0`, `rep4=0.9206`, vs `Exp-1b`'s `0.50` correctness).

---

## 9. Known Limitations & Non-Comparable Results

1. **Non-Comparable Validation Losses:** `Exp-1a`, `Exp-1b`, and `Exp-1c v2` report `sft_val` loss/PPL on different `sft_val.jsonl` distributions (`961` vs `515` vs `651` rows). Full cross-evaluation of all 3 checkpoints across a single unified `sft_val.jsonl` was omitted locally due to CPU forward-pass latency (`~500s+` for 126 `seq=512` batches without GPU).
2. **Historical Binary Checkpoint Digests:** Only `Stage-1` had a pre-existing file SHA-256 (`13af876a...`), which matched verbatim. Current SHA-256 digests for `Exp-1a`, `Exp-1b`, and `Exp-1c v2` are now anchored in Section 2.
3. **Evaluation Fidelity:** All `stage6a_v2` and `gsm8k_test[:100]` comparisons use unmodified Drive artifacts produced under identical runner code (`10b4bbc`..`38bbc9e`), verified locally by exact deterministic `math_01` parity (`exact_match_with_drive_json=True` on all 3 SFT models).

---

## 10. Evidence-Based Answers (Phase 4) & Overall Verdict

1. **Did `Exp-1c v2` improve mathematical accuracy?**
   - **Fact:** No. Exact-match math accuracy remained **`0/5`** on `stage6a_v2` and fell **`2/100 -> 0/100`** on `gsm8k_test[:100]`, where even the `2/100` in `Exp-1a`/`Exp-1b` were non-computational echo/guess hits (`idx=20, 31, 52`).
2. **Did it improve answer structure without improving actual reasoning?**
   - **Fact:** Yes. `Mode A math` concept/relevance scores rose sharply (`0.1528 -> 0.3333` at `1.0`; `0.2083 -> 0.3750` correctness, `0.8889` relevance, `0.8333` EOS, `0.1565` `repeat_4gram` at `1.12`), and `math_01`/`math_02` achieved `0.0` repetition with exact algebraic template steps while hallucinating intermediate arithmetic (`15 - 5 = 60`, `60 * 2.5 = 120`).
3. **Did science or general knowledge performance regress?**
   - **Fact:** Closed-book `science correctness` regressed substantially vs `Exp-1b` (`0.1667 -> 0.0833` at `1.0`; `0.3611 -> 0.1389` at `1.12`). General knowledge ticked up slightly at `1.12` (`0.1000 -> 0.1667`) via `gk_03` (`0.33`).
4. **Did repetition and EOS behavior improve consistently?**
   - **Fact:** Partially. On `stage6a_v2` at `rep=1.12`, `Exp-1c v2` achieved the lowest `repeat_4gram` (`0.3749` Mode A, `0.3570` Mode B, `0.2383` Continuation) and highest Mode B EOS (`0.6667`), and Mode A math EOS hit `0.8333`. However, Mode A overall EOS (`0.4074`) lagged `Exp-1a` (`0.6667`), and on greedy `gsm8k_test[:100]` (`rep=1.0`), `Exp-1b` remained best (`rep4=0.5078`, `eos=0.66` vs `0.5431`, `0.60`).
5. **Is Stage-1 retention worse than earlier experiments under identical evaluation?**
   - **Fact:** Yes — monotonically worse: `19.3049` (`Stage-1`) -> `30.0948` (`Exp-1a`) -> `31.9936` (`Exp-1b`) -> **`32.1638` (`Exp-1c v2`)** across `2,750,464` identical validation tokens.
6. **Which experiment is the strongest overall baseline?**
   - **`Exp-1b`** is the strongest balanced closed-book baseline (`Mode A rep=1.12` tied highest `0.1636` overall with `2.6x` higher `science` than `Exp-1c v2`, `2/100` on `gsm8k_test`, and best greedy `gsm8k` repetition `0.5078`/EOS `0.66`), while **`Exp-1c v2`** demonstrates clean step formatting when grounded (`Mode B` `rep=1.0` `0.2623` / `rep=1.12` `relevance=0.6469`, `eos=0.6667`).
7. **Most frequent failure categories:**
   - Across `gsm8k_test[:100]`: **(a) Arithmetic/reasoning computation errors inside formatted solutions** (`54–62%`: `55` `1a`, `62` `1b`, `54` `1c_v2`) and **(b) Repetition loops causing truncation** (`34–40%`: `35` `1a`, `34` `1b`, `40` `1c_v2`). On `stage6a_v2` Mode A: **science/CS looping hallucinations**, **exact numeric hallucinations**, **strict instruction failure (`0/3`)**, and **math template bleed (`inst_01`)**. *(Hypothesis supported by `math_drills` val PPL `1.2007` vs `smoltalk` val PPL `7.4665`: running `~4.5–5.6` epochs at peak `lr=1.2e-4` overfits low-entropy drills and degrades broader `smoltalk`/science generalization.)*

---

## 11. Recommended Next Research Direction

1. **Proceed to `Exp-2a` (Optimization & Epoch Calibration on Curated `Exp-1b` Distribution):** Reduce peak LR (`1.2e-4 -> 3e-5` or `4e-5`) and train `1–2` effective epochs (instead of `~4.5–5.6` epochs) to prevent `smoltalk`/`science` overfitting (`ppl 4.36 -> 7.47`) and reduce Stage-1 retention forgetting (`32.16` PPL). Keep `math_drills` absent or capped very small (`~300–500` varied items max) to avoid template bleed onto instruction following.
2. **Decouple Symbolic Arithmetic from `17.47M` Next-Token Weights:** Do not pursue further pure-token arithmetic drills for `nexus-20m`; ByteLevel BPE multi-digit splitting (`150 -> ['1', '50']`) and `17.47M` capacity reliably learn **equation setup syntax** (`math_01`, `math_02`), which can instead feed an external calculator/verifier tool at inference time once `Exp-2a` stabilizes coherence and instruction adherence.
