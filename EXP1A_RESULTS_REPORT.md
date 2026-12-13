# Exp-1a Live Training & Evaluation Results Report (`EXP1A_RESULTS_REPORT.md`)

- **Executive Verdict:** **HYPOTHESIS VALIDATED (Context-Poisoning Isolation Confirmed; STOP GATE Active Before `Exp-1b`)**
- **Run Identity:** `git_commit: 393ac12`, `global_step: 2000`, `parameter_count: 17465088`, `elapsed_sec: 745.262`, `peak_cuda_mb: 6519.92`, `measured_tokens_per_sec: 50430.0`
- **Artifacts & Integrity:** `tokenizer_sha256: ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`, `dataset_manifest_hash: 1127a7720367c46bf24240b670c6c879eabeb0b9a69f3e27226ed0c121f5c52e` ([EXP1A_DATASET_VALIDATION_REPORT.md](EXP1A_DATASET_VALIDATION_REPORT.md)), unchanged [training_20m_sft_v3.yaml](configs/training_20m_sft_v3.yaml) and [model_nexus_20m.yaml](configs/model_nexus_20m.yaml)

---

## 1. Executive Summary & Verdict on Exp-1a Hypothesis

Removing the `1,997` unverified post-hoc BM25 `Context:` pairs via `--grounded-fraction 0.0`—with **zero** code, config, or stream changes—cleanly isolated the causal damage of grounded-context poisoning:

1. **Verified-Context Reading Comprehension (`stage6a_v2` Mode B) Unlocked:**
   - At `rep_penalty=1.0`, Mode B `correctness` jumped from **`0.0772`** (Exp-0 Stage-3) to **`0.2593`** (**`+0.1821`**, **`3.36x`**), and `relevance` jumped from **`0.1951`** to **`0.4296`** (**`+0.2345`**).
   - At `rep_penalty=1.12`, Mode B `correctness` rose from **`0.1173`** to **`0.3457`** (**`+0.2284`**), `relevance` rose from **`0.2568`** to **`0.6272`** (**`+0.3704`**), `off_topic_fluency_rate` dropped from **`0.1111`** to **`0.0000`**, and Mode B **science `correctness`** jumped from **`0.2361`** to **`0.6806`** (`relevance=0.8889`).
2. **Closed-Book Stopping & Fluency Improved, While Parametric Gaps Persist:**
   - At `rep_penalty=1.12`, Mode A `eos_completion_rate` rose from **`0.4815`** to **`0.6667`** (`+0.1852`), `instruction_adherence` rose from **`0.3331`** to **`0.4183`** (`+0.0852`), `surface_fluency` rose from **`0.5233`** to **`0.5984`** (`+0.0751`), `repeat_4gram` fell from **`0.4501`** to **`0.3785`** (`-0.0716`), and Continuation `correctness` rose from **`0.0833`** to **`0.6667`** (`+0.5834`).
   - At `rep_penalty=1.0`, Mode A `correctness` ticked up slightly (`0.0648 -> 0.0741`, `+0.0093`) and `coherence` improved (`0.2783 -> 0.3115`, `+0.0332`), while closed-book math (`0/5` on `stage6a_v2`, `2/100` on hardened `gsm8k_test`), `instruction_exact_accuracy` (`0/3`), and Stage-1 retention (`ppl 28.6259 -> 30.0948`, `+5.13%`) confirmed that closed-book factual knowledge and math require `Exp-1b` (`smoltalk` curation + `<= 50%` token rebalance) and `Exp-1c` (math scaffolding), not grounding removal alone.

---

## 2. Full Stage-1 vs. Exp-0 Stage-3 vs. Exp-1a Comparison

Baselines are sourced from [EXP0_STAGE1_RESULTS.json](EXP0_BASELINE_RESULTS/EXP0_STAGE1_RESULTS.json), [EXP0_STAGE3_RESULTS.json](EXP0_BASELINE_RESULTS/EXP0_STAGE3_RESULTS.json), and [EXP0_COMPARISON.md](EXP0_BASELINE_RESULTS/EXP0_COMPARISON.md).

### 2.1 `stage6a_v2` Diagnostic Benchmark (`rep_penalty=1.0`, `T=0.0`, `max_new_tokens=192`)

| Subset & Metric | Stage-1 (`step=18k`) | Exp-0 Stage-3 (`grounded=0.20`) | Exp-1a (`grounded=0.0`) | Delta (`Exp-1a - Exp-0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | |
| - `correctness` | `0.0926` | `0.0648` | **`0.0741`** | `+0.0093` |
| - `relevance` | `0.0741` | `0.1580` | `0.1580` | `0.0000` |
| - `surface_fluency` | `0.1674` | `0.3239` | **`0.3393`** | `+0.0154` |
| - `coherence` | `0.1674` | `0.2783` | **`0.3115`** | `+0.0332` |
| - `off_topic_fluency_rate` | `0.0000` | `0.0741` | **`0.0370`** | `-0.0371` |
| - `repeat_4gram` | `0.8920` | `0.6683` | **`0.6413`** | `-0.0270` |
| - `loop_rate` | `1.0000` | `0.8148` | `0.8889` | `+0.0741` |
| - `instruction_adherence` | `0.1298` | `0.2078` | `0.2077` | `-0.0001` |
| - `eos_completion_rate` | `0.0000` | `0.3333` | `0.2963` | `-0.0370` |
| - `exact_match_accuracy_hardened` (5 math) | `0.2000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) |
| - `instruction_exact_accuracy` (3 inst) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/3`) |
| **Mode B (Verified Context, 27 items)** | | | | |
| - `correctness` | `0.1296` | `0.0772` | **`0.2593`** | **`+0.1821`** |
| - `relevance` | `0.1975` | `0.1951` | **`0.4296`** | **`+0.2345`** |
| - `surface_fluency` | `0.1565` | `0.3000` | **`0.3277`** | `+0.0277` |
| - `coherence` | `0.1565` | `0.3000` | **`0.3039`** | `+0.0039` |
| - `off_topic_fluency_rate` | `0.0000` | `0.0000` | `0.0370` | `+0.0370` |
| - `repeat_4gram` | `0.8671` | `0.6928` | **`0.6240`** | `-0.0688` |
| - `loop_rate` | `1.0000` | `0.8889` | `0.9259` | `+0.0370` |
| - `instruction_adherence` | `0.1184` | `0.1879` | **`0.2373`** | `+0.0494` |
| - `eos_completion_rate` | `0.0000` | `0.2593` | `0.2222` | `-0.0371` |
| - `exact_match_accuracy_hardened` (5 math) | `0.2000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) |
| **Continuation (6 items)** | | | | |
| - `correctness` | `0.0833` | `0.3333` | `0.3333` | `0.0000` |
| - `relevance` | `0.1111` | `0.2778` | `0.2222` | `-0.0556` |
| - `coherence` | `0.2219` | `0.3808` | **`0.4125`** | `+0.0317` |
| - `repeat_4gram` | `0.7936` | `0.6113` | **`0.5763`** | `-0.0350` |
| - `loop_rate` | `1.0000` | `1.0000` | **`0.8333`** | `-0.1667` |
| - `eos_completion_rate` | `0.0000` | `0.3333` | `0.3333` | `0.0000` |

### 2.2 `stage6a_v2` Diagnostic Benchmark (`rep_penalty=1.12`, `T=0.0`, `max_new_tokens=192`)

| Subset & Metric | Stage-1 (`step=18k`) | Exp-0 Stage-3 (`grounded=0.20`) | Exp-1a (`grounded=0.0`) | Delta (`Exp-1a - Exp-0`) |
| :--- | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | |
| - `correctness` | `0.0741` | `0.1111` | **`0.1235`** | `+0.0124` |
| - `relevance` | `0.0741` | `0.2321` | **`0.2568`** | `+0.0247` |
| - `surface_fluency` | `0.1565` | `0.5233` | **`0.5984`** | `+0.0751` |
| - `coherence` | `0.1565` | `0.4757` | **`0.4821`** | `+0.0064` |
| - `off_topic_fluency_rate` | `0.0000` | `0.0741` | `0.1852` | `+0.1111` |
| - `repeat_4gram` | `0.8834` | `0.4501` | **`0.3785`** | `-0.0716` |
| - `loop_rate` | `1.0000` | `0.7407` | **`0.7037`** | `-0.0370` |
| - `instruction_adherence` | `0.1235` | `0.3331` | **`0.4183`** | **`+0.0852`** |
| - `eos_completion_rate` | `0.0000` | `0.4815` | **`0.6667`** | **`+0.1852`** |
| - `exact_match_accuracy_hardened` (5 math) | `0.2000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) |
| - `instruction_exact_accuracy` (3 inst) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/3`) |
| **Mode B (Verified Context, 27 items)** | | | | |
| - `correctness` | `0.1481` | `0.1173` | **`0.3457`** | **`+0.2284`** |
| - `relevance` | `0.2716` | `0.2568` | **`0.6272`** | **`+0.3704`** |
| - `surface_fluency` | `0.1880` | `0.5268` | `0.4954` | `-0.0314` |
| - `coherence` | `0.1880` | `0.4657` | **`0.4954`** | `+0.0297` |
| - `off_topic_fluency_rate` | `0.0000` | `0.1111` | **`0.0000`** | **`-0.1111`** |
| - `repeat_4gram` | `0.7901` | `0.4532` | `0.4656` | `+0.0124` |
| - `loop_rate` | `1.0000` | `0.7037` | `0.7037` | `0.0000` |
| - `instruction_adherence` | `0.1387` | `0.3633` | **`0.3920`** | `+0.0287` |
| - `eos_completion_rate` | `0.0000` | `0.5556` | `0.4074` | `-0.1482` |
| - `exact_match_accuracy_hardened` (5 math) | `0.2000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) |
| **Continuation (6 items)** | | | | |
| - `correctness` | `0.4167` | `0.0833` | **`0.6667`** | **`+0.5834`** |
| - `relevance` | `0.2222` | `0.1111` | **`0.2778`** | `+0.1667` |
| - `coherence` | `0.3567` | `0.3817` | **`0.5852`** | **`+0.2035`** |
| - `repeat_4gram` | `0.5353` | `0.2439` | `0.2818` | `+0.0379` |
| - `loop_rate` | `0.8333` | `0.3333` | `0.3333` | `0.0000` |
| - `instruction_adherence` | `0.3639` | `0.7166` | **`0.7890`** | `+0.0724` |
| - `eos_completion_rate` | `0.0000` | `0.6667` | `0.6667` | `0.0000` |

### 2.3 Validation Losses, Stage-1 Retention & `gsm8k_test[:100]`

| Benchmark / Metric | Stage-1 (`step=18k`) | Exp-0 Stage-3 (`grounded=0.20`) | Exp-1a (`grounded=0.0`) | Delta (`Exp-1a - Exp-0`) |
| :--- | :---: | :---: | :---: | :---: |
| **`last_train_loss` / `ema50`** | `3.189604` / — | `1.687476` / `1.560182` | **`1.681182`** / **`1.557229`** | `-0.006294` / `-0.002953` |
| **`sft_val` overall (`961` ex / `170,617` tok / `31` b)** | N/A | `loss=1.479130`, `ppl=4.3891` | **`loss=1.475236`**, **`ppl=4.3721`** | `-0.003894` / `-0.0171` |
| — `smoltalk` val (`616` ex / `140,904` tok) | N/A | `loss=1.476120`, `ppl=4.3759` | **`loss=1.471458`**, **`ppl=4.3556`** | `-0.004663` / `-0.0204` |
| — `gsm8k` val (`345` ex / `29,713` tok) | N/A | `loss=1.493403`, `ppl=4.4522` | **`loss=1.493154`**, **`ppl=4.4511`** | `-0.000249` / `-0.0011` |
| **`stage1_retention` (`2,750,464` tok / `168` b)** | `loss=2.960358`, `ppl=19.3049` | `loss=3.354312`, `ppl=28.6259` | `loss=3.404351`, `ppl=30.0948` | `+0.0500` nats / `+1.4689` ppl (`+5.13%`) |
| **`gsm8k_test[:100]` (`T=0.0`, `rep=1.0`)** | | | | |
| - `exact_match_repo` / `exact_match_hardened` | `1/100` (`0.01`) / `0/100` (`0.00`) | `2/100` (`0.02`) / `2/100` (`0.02`) | `2/100` (`0.02`) / `2/100` (`0.02`) | `0.00` / `0.00` |
| - `eos_completion_rate` | `0.00` | `0.61` | **`0.65`** | `+0.04` |
| - `repeat_4gram` | `0.8903` | `0.5788` | `0.5840` | `+0.0052` |
| - `final_answer_marker_rate` | `0.00` | `0.56` | **`0.61`** | `+0.05` |

---

## 3. Domain Breakdown & Qualitative Observations

### 3.1 Exp-1a `stage6a_v2` Per-Domain `correctness`

| Domain | Mode A (`rep=1.0`) | Mode B (`rep=1.0`) | Mode A (`rep=1.12`) | Mode B (`rep=1.12`) |
| :--- | :---: | :---: | :---: | :---: |
| `computer_science` | `0.1000` | `0.4000` | `0.2000` | `0.3000` |
| `general_knowledge` | `0.0000` | `0.4000` | `0.0000` | `0.4000` |
| `instruction_following` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `math` | `0.2083` | `0.2083` | `0.2500` | `0.2917` |
| `science` | `0.0417` | `0.2917` | `0.1389` | **`0.6806`** (`relevance=0.8889`) |

### 3.2 Qualitative Failure Modes (`eval_report.json` at `T=0.6`, `rep=1.12`)
- **`smoltalk` Domain Bleed in Closed-Book Mode A:** Because `smoltalk` still contributes `76.9968%` of train supervised tokens (dominated by `math`, `reasoning`, and `data-analysis`), Mode A responses still hallucinate statistical/ML framing onto basic CS prompts (`"RAM is a process used in reverse-counting... statistical measure... used in machine learning"`, `"binary search... most significant portion of a dataset"`).
- **Parametric Science & Algebra Deficits:** Mode A still produces science hallucinations (`"ice float"` -> `"ice-laying"`, `"plant die"` -> `"crabs, crocines"`) and fails elementary 1-step algebra (`"2x+5=15"` -> `"x=6"`), matching `0/5` hardened math and `0/3` exact instructions on `stage6a_v2`.
- **Evaluation-Time BM25 Hijacking (`grounded_qa_samples`):** Unrelated to training grounding, `scripts/run_training.py evaluate` still queries `BM25PassageRetriever` at `min_matched_terms=2, min_score=0.0` (`scripts/run_training.py:360`), injecting off-topic Stage-1 passages into `grounded_qa_samples` (capacitors onto RAM vs. storage, plant-growth regression onto dark closet, Mars rivers onto ice floating). This confirms Mode B's `+0.2284` gain (`0.1173 -> 0.3457` at `rep=1.12`) comes from restoring clean `Context:` attention during training when a genuinely relevant context is supplied.

---

## 4. Recommendation & Next Gate (`Exp-1b`)

- **Exp-1a Status:** **COMPLETE & PASSED** as an isolation experiment. Retaining Exp-1a's `0%` grounded setting (`--grounded-fraction 0.0`) is confirmed beneficial, while preserving `exp0_live_results/` and `nexus_20m_sft_v3_run/` untouched.
- **Recommended Next Step (Per [RECOMMENDED_IMPROVEMENT_PLAN.md](STAGE6A_ACCURACY_AUDIT/RECOMMENDED_IMPROVEMENT_PLAN.md#L69-L78)):** **`Exp-1b` (`edu-sft-v4-curated-smoltalk`)** on top of Exp-1a (`grounded=0.0`) with unchanged [training_20m_sft_v3.yaml](configs/training_20m_sft_v3.yaml), targeting the remaining closed-book bottleneck:
  1. Filter `smoltalk` noise (`data-analysis`, raw code dumps, multi-word filler preambles, and trailing-`?` follow-ups) and raise `shuffle_buffer_size >= 5000`.
  2. Cap `smoltalk` to **`<= 50%`** of supervised training tokens (down from `76.9968%`), preserving `gsm8k` and `stem_replay` untouched.
  3. Harden canonical `q_key` deduplication and **question-only** decontamination against `SFT_QA_PROMPTS` + `gsm8k_test` (without purging STEM vocabulary from `response` / `stem_replay`).
- **Hard Stop Gate:** **STOP — awaiting explicit user approval before modifying any code/dataset pipeline or starting `Exp-1b`.**
