# Exp-1b Live Training & Evaluation Results Report (`EXP1B_RESULTS_REPORT.md`)

- **Executive Verdict:** **MIXED / PARTIAL PASS (Closed-Book Science & Overall Mode A Improved; Token Shrink Induced `~5.65`-Epoch Overfitting & Math/CS Remain Unresolved; STOP GATE Active Before `Exp-1c`)**
- **Run Identity:** `git_commit: e6c1bf1`, `global_step: 2000`, `parameter_count: 17465088`, `elapsed_sec: 728.403`, `peak_cuda_mb: 6519.92`, `measured_tokens_per_sec: 50585.0`
- **Artifacts & Integrity:** `tokenizer_sha256: ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`, `dataset_manifest_hash: abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3` ([EXP1B_DATASET_VALIDATION_REPORT.md](EXP1B_DATASET_VALIDATION_REPORT.md)), unchanged [training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml) and [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml)

---

## 1. Executive Summary

Curating `smoltalk` (removing `data-analysis`, code blocks, trailing `?`, duplicates, and eval leaks) and rebalancing `smoltalk` train supervised tokens from `76.9968%` down to `49.6538%` (`767,419 / 1,545,540`) while keeping `training_20m_sft_v3.yaml` unchanged produced clear directional signal alongside a key optimization finding:

1. **Closed-Book Mode A Overall & Science Improved:**
   - At `rep_penalty=1.0`, Mode A `correctness` rose `0.0741` (Exp-1a) -> **`0.0895`** (`science: 0.0417 -> 0.1667`, `relevance: 0.1580 -> 0.2222`, `eos: 0.2963 -> 0.3333`).
   - At `rep_penalty=1.12`, Mode A `correctness` rose `0.1235` -> **`0.1636`** (`science: 0.1389 -> 0.3611`, `gk: 0.0000 -> 0.1000`, `relevance: 0.2568 -> 0.3210`).
   - Mode B (`rep_penalty=1.12`) held top ground (`0.3457 -> 0.3494`, `eos: 0.4074 -> 0.6296`, `repeat_4gram: 0.4656 -> 0.3769`).
2. **Smaller Token Pool Overfitted Under `2,000` Steps / `lr=1.2e-4`:**
   - Halving train tokens (`3.37M -> 1.55M`) while fixing `2,000` steps increased exposure from `~1.9` epochs (`Exp-1a`) to `~4.1` batch-32 epochs overall (`64k / 11.3k = 5.65` example passes).
   - Consequently, `gsm8k` val perplexity improved (`4.4511 -> 3.9406`), while `smoltalk` val perplexity worsened (`4.3556 -> 7.3763`), `stage1_retention` drifted further (`30.0948 -> 31.9936`), and Mode A `rep=1.12` EOS/looping regressed (`0.6667 -> 0.3704` EOS; `0.3785 -> 0.4799` `repeat_4gram`)—directly confirming why `Exp-2a` (lowering LR & epochs) is required after `Exp-1c`.
3. **Math (`0/5`, `2/100` GSM8K), CS, and Instruction Accuracy Remain Bottlenecked:**
   - `gsm8k_test[:100]` stayed at `2/100` (`0.02`) repo & hardened, though `final_answer_marker_rate` improved `0.61 -> 0.66` and `repeat_4gram` fell `0.5840 -> 0.5078`. Solitary `<<calc>>` erasure and lack of 1–2 step arithmetic/algebra drills still prevent algebraic solving (`2x+5=15 -> (15/2)x/2`, `60*2.5 -> 360`).

---

## 2. Full Stage-1 vs. Exp-0 vs. Exp-1a vs. Exp-1b Comparison

Baselines are sourced from [EXP0_STAGE1_RESULTS.json](../exp0/EXP0_STAGE1_RESULTS.json), [EXP0_STAGE3_RESULTS.json](../exp0/EXP0_STAGE3_RESULTS.json), and [EXP1A_RESULTS_REPORT.md](../exp1a/EXP1A_RESULTS_REPORT.md).

### 2.1 `stage6a_v2` Diagnostic Benchmark (`rep_penalty=1.0`, `T=0.0`, `max_new_tokens=192`)

| Subset & Metric | Exp-0 Stage-3 | Exp-1a (`grounded=0.0`) | Exp-1b (`curated, <=50%`) | Delta (`Exp-1b - Exp-1a`) |
| :--- | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | |
| - `correctness` | `0.0648` | `0.0741` | **`0.0895`** | **`+0.0154`** |
| - `relevance` | `0.1580` | `0.1580` | **`0.2222`** | **`+0.0642`** |
| - `coherence` / `surface_fluency` | `0.2783` / `0.3239` | `0.3115` / `0.3393` | **`0.3157`** / `0.3157` | `+0.0042` / `-0.0236` |
| - `repeat_4gram` / `loop_rate` | `0.6683` / `0.8148` | **`0.6413`** / `0.8889` | `0.6459` / `1.0000` | `+0.0046` / `+0.1111` |
| - `instruction_adherence` / `eos_completion_rate` | `0.2078` / `0.3333` | `0.2077` / `0.2963` | **`0.2266` / `0.3333`** | `+0.0189` / `+0.0370` |
| - `exact_match_accuracy_hardened` (5 math) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) |
| **Mode B (Verified Context, 27 items)** | | | | |
| - `correctness` / `relevance` | `0.0772` / `0.1951` | **`0.2593` / `0.4296`** | `0.2068` / `0.4049` | `-0.0525` / `-0.0247` |
| - `repeat_4gram` / `eos_completion_rate` | `0.6928` / `0.2593` | **`0.6240`** / `0.2222` | `0.6442` / `0.2222` | `+0.0202` / `0.0000` |
| **Continuation (6 items)** | | | | |
| - `correctness` / `eos_completion_rate` | `0.3333` / `0.3333` | `0.3333` / `0.3333` | **`0.4167` / `0.5000`** | **`+0.0834` / `+0.1667`** |

### 2.2 `stage6a_v2` Diagnostic Benchmark (`rep_penalty=1.12`, `T=0.0`, `max_new_tokens=192`)

| Subset & Metric | Exp-0 Stage-3 | Exp-1a (`grounded=0.0`) | Exp-1b (`curated, <=50%`) | Delta (`Exp-1b - Exp-1a`) |
| :--- | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | |
| - `correctness` | `0.1111` | `0.1235` | **`0.1636`** | **`+0.0401`** |
| - `relevance` | `0.2321` | `0.2568` | **`0.3210`** | **`+0.0642`** |
| - `coherence` / `surface_fluency` | `0.4757` / `0.5233` | **`0.4821` / `0.5984`** | `0.4035` / `0.4878` | `-0.0786` / `-0.1106` |
| - `repeat_4gram` / `loop_rate` | `0.4501` / `0.7407` | **`0.3785` / `0.7037`** | `0.4799` / `0.7778` | `+0.1014` / `+0.0741` |
| - `instruction_adherence` / `eos_completion_rate` | `0.3331` / `0.4815` | **`0.4183` / `0.6667`** | `0.3911` / `0.3704` | `-0.0272` / `-0.2963` |
| - `exact_match_accuracy_hardened` (5 math) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) |
| **Mode B (Verified Context, 27 items)** | | | | |
| - `correctness` / `relevance` | `0.1173` / `0.2568` | `0.3457` / **`0.6272`** | **`0.3494`** / `0.5531` | `+0.0037` / `-0.0741` |
| - `repeat_4gram` / `eos_completion_rate` | `0.4532` / `0.5556` | `0.4656` / `0.4074` | **`0.3769` / `0.6296`** | **`-0.0887` / `+0.2222`** |
| **Continuation (6 items)** | | | | |
| - `correctness` / `repeat_4gram` | `0.0833` / `0.2439` | **`0.6667`** / `0.2818` | `0.4167` / **`0.2469`** | `-0.2500` / `-0.0349` |

### 2.3 Validation Losses, Stage-1 Retention & `gsm8k_test[:100]`

| Benchmark / Metric | Exp-0 Stage-3 | Exp-1a (`grounded=0.0`) | Exp-1b (`curated, <=50%`) | Delta (`Exp-1b - Exp-1a`) |
| :--- | :---: | :---: | :---: | :---: |
| **`last_train_loss` / `ema50`** | `1.687476` / `1.560182` | `1.681182` / `1.557229` | `1.633330` / `1.629068` | `-0.0479` / `+0.0718` |
| **`sft_val` overall** | `1.4791` (`4.3891` ppl, `961` ex) | `1.4752` (`4.3721` ppl, `961` ex) | `1.7529` (`5.7712` ppl, `515` ex) | Different curated `val` |
| — `gsm8k` val | `1.4934` (`4.4522` ppl, `345` ex) | `1.4932` (`4.4511` ppl, `345` ex) | **`1.3713` (`3.9406` ppl, `319` ex)** | **`-0.5105` ppl** |
| — `smoltalk` val | `1.4761` (`4.3759` ppl, `616` ex) | `1.4715` (`4.3556` ppl, `616` ex) | `1.9983` (`7.3763` ppl, `196` ex) | `+3.0207` ppl (overfit) |
| **`stage1_retention` (`2,750,464` tok)** | `3.3543` (`28.6259` ppl) | `3.4044` (`30.0948` ppl) | `3.4655` (`31.9936` ppl) | `+1.8988` ppl (`+6.31%`) |
| **`gsm8k_test[:100]` (`T=0.0`, `rep=1.0`)** | | | | |
| - `exact_match_repo` / `hardened` | `2/100` (`0.02`) / `2/100` | `2/100` (`0.02`) / `2/100` | `2/100` (`0.02`) / `2/100` | `0.00` / `0.00` |
| - `eos_completion_rate` / `marker` | `0.61` / `0.56` | `0.65` / `0.61` | **`0.66` / `0.66`** | `+0.01` / `+0.05` |
| - `repeat_4gram` | `0.5788` | `0.5840` | **`0.5078`** | **`-0.0762`** |

---

## 3. Per-Domain Breakdown & Qualitative Observations

| Exp-1b Domain `correctness` | Mode A (`rep=1.0`) | Mode B (`rep=1.0`) | Mode A (`rep=1.12`) | Mode B (`rep=1.12`) |
| :--- | :---: | :---: | :---: | :---: |
| `computer_science` | `0.1000` | `0.1000` | `0.1000` | **`0.4667`** |
| `general_knowledge` | `0.0000` | `0.4000` | `0.1000` | **`0.5000`** |
| `instruction_following` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `math` | `0.1528` | `0.2083` | `0.2083` | `0.2500` |
| `science` | `0.1667` | `0.3055` | **`0.3611`** | **`0.5167`** |

- **`data-analysis` Bleed Reduced, Math Bleed Remaining:** Curing `smoltalk` eliminated `"RAM is a statistical measure used in machine learning"` and raised `Mode A science` (`0.1389 -> 0.3611` at `1.12`). However, `An algorithm is...` still bled into quadratic polynomials (`"polynomial equation of the form ax^2 + bx + c = 0"`) because `gsm8k + smoltalk math` remain ~`50%` of train tokens without clean CS separation.
- **Unresolved Elementary Algebra & Word-Problem Math:** `solve for x: 2x+5=15` (`x = (15/2)x/2`) and `60 * 2.5 = 360` fail due to missing 1–2 step arithmetic/algebra drills and solitary `<<calc>>` stripping in `gsm8k`.

---

## 4. Recommendation & Next Gate (`Exp-1c`)

Per [RECOMMENDED_IMPROVEMENT_PLAN.md](../../../STAGE6A_ACCURACY_AUDIT/RECOMMENDED_IMPROVEMENT_PLAN.md#L81-L90):
1. **Proceed to `Exp-1c` (`edu-sft-v4-math`):** Keep Exp-1b's `--grounded-fraction 0.0` + curation + canonical dedup + question-only decontam, preserve non-redundant `<<expr=val>>` arithmetic steps in `clean_gsm8k_answer`, and add ~`2k–4k` disjoint 1–2 step arithmetic/linear-algebra drills (`ax + b = c`, GCD, percentages, `speed * time`) formatted with `\n\nFinal Answer: <N>` (keeping `configs/training_20m_sft_v3.yaml` unchanged as the single-variable bridge before `Exp-2a` fixes LR `1.2e-4 -> 4e-5` & epoch count).
2. **Hard Stop Gate:** **STOP — awaiting explicit user approval before writing `EXP1B_RESULTS_REPORT.md` to git or starting `Exp-1c`.**
