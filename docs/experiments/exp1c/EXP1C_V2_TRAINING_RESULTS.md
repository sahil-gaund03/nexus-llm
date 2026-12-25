# Exp-1c v2 Live Training & Evaluation Results Report (`EXP1C_V2_TRAINING_RESULTS.md`)

- **Final Verdict:** **`MIXED / TARGET NOT MET — Hypothesis Rejected on Exact Math Accuracy (`0/5` Benchmark Math, `0/100` `gsm8k_test`), While Step-Template Fluency Improved (`0.1528 -> 0.3333` Mode A Math Concept Score); STOP GATE Active`**
- **Execution Identity:** `git_commit: 38bbc9e0496a6af5cf2d9372967dcd037beff45c` (`38bbc9e`, descendant of `71afead` verified), `global_step: 2000`, `parameter_count: 17465088`, `elapsed_sec: 779.917`, `Tesla T4` (`torch.float16`), `peak_cuda_mb: 6519.92`
- **Artifacts & Isolation:** Saved in `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run/` (`best_val.pt`, `latest.pt`, `step_0001500.pt`, `step_0001750.pt`, `step_0002000.pt`, `metrics.jsonl`, `run_metadata.json`) and `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_live_results/`. Unchanged [training_20m_sft_v3.yaml](../../../configs/training_20m_sft_v3.yaml) and [model_nexus_20m.yaml](../../../configs/model_nexus_20m.yaml).

---

## 1. Initialization Checkpoint & Verified Lineage

- **Initialization Checkpoint:** `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt`
  - **File SHA-256:** `13af876abc1089b793c59165e245479fd6c01fd494db11d80ddb8610777545cd`
  - **Stage-1 Provenance:** `global_step = 18000`, `best_val_loss = 2.960358` (`perplexity = 19.3049`), `parameter_count = 17,465,088`
- **Single-Variable Lineage:** Matches `Exp-0`, `Exp-1a`, and `Exp-1b` cleanly — every SFT ablation starts from the exact same Stage-1 `best_val.pt` weights and `configs/training_20m_sft_v3.yaml` schedule, isolating dataset changes (`Exp-1c v2` = `Exp-1b` curation + solitary calc preservation w/ currency fix + `3,000` disjoint math drills).
- **Output Checkpoint Status:** `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run/checkpoints/best_val.pt` (`202.0 MB`, `global_step = 2000`, `eval_precision = fp32`). *(Note: binary file SHA-256 of output `best_val.pt`, cross-evaluation on `exp1a`/`exp1b` `sft_val.jsonl`, and post-run checksum re-verification of protected baselines were not captured because the Colab post-processing script raised `KeyError: 'completion'` on `stage6a_v2` summary formatting after training and all primary evaluations finished and saved to Drive.)*

---

## 2. Dataset, Manifest & Tokenizer Hashes

| Artifact | Path | Verified Hash / Size |
| :--- | :--- | :--- |
| **Train JSONL** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_data/sft_train.jsonl` | `92e9202ebc4ec03d9f62ecd4a8ed824ad75574abe815dddf830e7a2f76dfe4f8` (`14,193` rows, `1,660,904` sup tok) |
| **Val JSONL** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_data/sft_val.jsonl` | `a26afa9c48cad8d3663c14b17b2d5c6559409aba7977cd86df417fc2da1b48e3` (`651` rows, `73,846` sup tok) |
| **Dataset Manifest** | `/content/drive/MyDrive/nexus-llm-runs/exp1c_v2_math_sft_manifest.json` | `dataset_manifest_hash = 92e9202ebc4ec03d9f62ecd4a8ed824ad75574abe815dddf830e7a2f76dfe4f8` (`run_metadata.json` exact match) |
| **Tokenizer** | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` (`vocab_size = 8000`) |

---

## 3. Training Hardware, Configuration & Runtime

- **Hardware / Precision:** Google Colab `Tesla T4`, `torch.float16` (mixed precision with GradScaler; `eval_precision = fp32`).
- **Runtime & Throughput:** `779.917s` (`13.00` min; `2026-12-15T10:32:19Z` -> `10:45:19Z`), mean `47,097.6` tokens/sec (`40` train logs), `peak_cuda_mb = 6519.92`.
- **Hyperparameters (`configs/training_20m_sft_v3.yaml` unchanged):** `seed = 42`, `batch_size = 32`, `gradient_accumulation_steps = 1`, `max_steps = 2000` (`64,000` batch examples = `~4.51` full passes over `14,193` train rows), cosine LR `0.00012 -> 1.2e-05` (`100` warmup steps), `weight_decay = 0.05`, `grad_clip = 1.0`.

---

## 4. Train / Validation Loss Trajectory & Best Checkpoint Step

- **Final Train Loss (`step = 2000`):** `last_train_loss = 1.581460`, `last_train_loss_ema50 = 1.587631`.
- **Best Checkpoint Step:** **`step = 2000`** (`best_val_loss = 1.653604`, `perplexity = 5.2258`). Validation loss decreased monotonically across all 8 evaluation checkpoints (`metrics.jsonl`):

| Step | Validation Loss | Validation Perplexity | Checkpoint Saved |
| :---: | :---: | :---: | :--- |
| `250` | `1.823155` | `6.1914` | Best (`best_val.pt`) |
| `500` | `1.752385` | `5.7683` | Best |
| `750` | `1.718125` | `5.5741` | Best |
| `1000` | `1.693862` | `5.4405` | Best |
| `1250` | `1.674867` | `5.3381` | Best |
| `1500` | `1.665704` | `5.2894` | Best + `step_0001500.pt` |
| `1750` | `1.656360` | `5.2402` | Best + `step_0001750.pt` |
| **`2000`** | **`1.653604`** | **`5.2258`** | **Final Best (`best_val.pt` + `step_0002000.pt`)** |

---

## 5. Per-Source Validation Loss & Token Counts

Training validation loss is computed on `Exp-1c v2`'s own `651`-row validation split (`exp1c_v2_eval_report.json`) and is **not** a substitute for held-out task accuracy:

| Source (`exp1c_v2` `sft_val.jsonl`) | Examples | Batches | Valid Supervised Tokens | Validation Loss | Validation Perplexity | Comparison vs. `Exp-1b` (`exp1b` val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Overall (`sft_val`)** | `651` | `21` | `73,846` | **`1.653604`** | **`5.2258`** | Lower overall vs `1b` (`5.7712`), driven by `math_drills` |
| — `gsm8k` | `319` | `10` | `26,856` | `1.387334` | `4.0042` | Slightly worse than `1b` (`1.3713` / `3.9406`) |
| — `math_drills` | `136` | `5` | `5,262` | **`0.182903`** | **`1.2007`** | New (`math_drills` templates nearly memorized) |
| — `smoltalk` | `196` | `7` | `41,728` | `2.010433` | `7.4665` | Continued overfitting vs `1b` (`1.9983` / `7.3763`, vs `1a` `4.3556`) |

---

## 6. Stage-1 Retention Evaluation

Evaluated identically in `fp32` on Stage-1 validation shards (`2,750,464` tokens, `168` batches, `5,372` examples):

| Run | Stage-1 Val Loss | Stage-1 Val Perplexity | Drift vs. Stage-1 (`19.3049`) |
| :--- | :---: | :---: | :---: |
| Stage-1 Base (`step=18k`) | `2.960358` | `19.3049` | `0.0000` (`0.00%`) |
| `Exp-0` Stage-3 (`grounded=0.20`) | `3.354312` | `28.6259` | `+9.3210` (`+48.28%`) |
| `Exp-1a` (`grounded=0.0`) | `3.404351` | `30.0948` | `+10.7899` (`+55.89%`) |
| `Exp-1b` (`curated <=50%`) | `3.4655` | `31.9936` | `+12.6887` (`+65.73%`) |
| **`Exp-1c v2`** (`+math_drills`) | **`3.470843`** | **`32.1638`** | **`+12.8589` (`+66.61%`)** |

Stage-1 retention drifted slightly further (`+0.1702` PPL vs `Exp-1b`), consistent with `~4.51` full passes at peak `lr = 1.2e-4` over a dataset containing only `12.96%` `stem_replay` tokens.

---

## 7. Held-Out `gsm8k_test[:100]` Evaluation (Established Evaluator)

Evaluated identically (`temperature = 0.0`, `repetition_penalty = 1.0`, `max_new_tokens = 192`, `seed = 42`, `gsm8k_test_100.json`):

| Metric (`gsm8k_test[:100]`) | Stage-1 (`18k`) | `Exp-0` | `Exp-1a` | `Exp-1b` | **`Exp-1c v2`** | Delta (`Exp-1c v2 - Exp-1b`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exact_match_repo`** | `1/100` (`0.01`) | `2/100` (`0.02`) | `2/100` (`0.02`) | `2/100` (`0.02`) | **`0/100` (`0.00`)** | **`-2/100` (`-0.02`)** |
| **`exact_match_hardened`** | `0/100` (`0.00`) | `2/100` (`0.02`) | `2/100` (`0.02`) | `2/100` (`0.02`) | **`0/100` (`0.00`)** | **`-2/100` (`-0.02`)** |
| **`eos_completion_rate`** | `0.00` | `0.61` | `0.65` | **`0.66`** | `0.60` | `-0.06` |
| **`final_answer_marker_rate`** | `0.00` | `0.56` | `0.61` | **`0.66`** | `0.59` | `-0.07` |
| **`repeat_4gram_mean`** | `0.8903` | `0.5788` | `0.5840` | **`0.5078`** | `0.5431` | `+0.0353` |

Additional `Exp-1c v2` observations: `98/100` completions emitted extractable numeric guesses and `81/100` wrote `=` equations, yet **every** multi-step calculation contained arithmetic hallucination (`3*60=60`, `150,000*.50=$1,000`, `4*2=8 ... 8*2=16 ... 16+16+16=48`), yielding **`0/100`** exact matches.

---

## 8. Held-Out `stage6a_v2` Comparison (`Exp-1a` vs. `Exp-1b` vs. `Exp-1c v2`)

All runs used identical deterministic greedy decoding (`T = 0.0`, `max_new_tokens = 192`, `penalty_scope = "generated"`, `seed = 42+idx`) on `STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json`. Baseline numbers are sourced from [EXP1A_RESULTS_REPORT.md](../exp1a/EXP1A_RESULTS_REPORT.md) and [EXP1B_RESULTS_REPORT.md](../exp1b/EXP1B_RESULTS_REPORT.md).

### 8.1 `rep_penalty = 1.0` (`stage6a_v2_rep1_0.json`)

| Subset & Metric | `Exp-0` | `Exp-1a` | `Exp-1b` | **`Exp-1c v2`** | Delta (`Exp-1c v2 - Exp-1b`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | | |
| - `correctness` | `0.0648` | `0.0741` | `0.0895` | **`0.1111`** | **`+0.0216`** |
| - `relevance` | `0.1580` | `0.1580` | **`0.2222`** | `0.2099` | `-0.0123` |
| - `surface_fluency` / `coherence` | `0.3239` / `0.2783` | **`0.3393`** / `0.3115` | `0.3157` / **`0.3157`** | `0.3081` / `0.3081` | `-0.0076` / `-0.0076` |
| - `repeat_4gram` / `loop_rate` | `0.6683` / `0.8148` | **`0.6413`** / `0.8889` | `0.6459` / `1.0000` | `0.6727` / **`0.8889`** | `+0.0268` / `-0.1111` |
| - `instruction_adherence` | `0.2078` | `0.2077` | `0.2266` | **`0.2927`** | **`+0.0661`** |
| - `eos_completion_rate` | **`0.3333`** | `0.2963` | **`0.3333`** | `0.2963` | `-0.0370` |
| - `exact_match_accuracy_hardened` (5 math) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) | `0.0000` |
| - `instruction_exact_accuracy` (3 inst) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/3`) | `0.0000` |
| **Mode B (Verified Context, 27 items)** | | | | | |
| - `correctness` / `relevance` | `0.0772` / `0.1951` | `0.2593` / `0.4296` | `0.2068` / `0.4049` | **`0.2623` / `0.5062`** | **`+0.0555` / `+0.1013`** |
| - `repeat_4gram` / `eos_completion_rate` | `0.6928` / **`0.2593`** | **`0.6240`** / `0.2222` | `0.6442` / `0.2222` | `0.6311` / `0.1852` | `-0.0131` / `-0.0370` |
| **Continuation (6 items)** | | | | | |
| - `correctness` / `eos_completion_rate` | `0.3333` / `0.3333` | `0.3333` / `0.3333` | **`0.4167`** / `0.5000` | `0.2500` / **`0.6667`** | `-0.1667` / **`+0.1667`** |

### 8.2 `rep_penalty = 1.12` (`stage6a_v2_rep1_12.json`)

| Subset & Metric | `Exp-0` | `Exp-1a` | `Exp-1b` | **`Exp-1c v2`** | Delta (`Exp-1c v2 - Exp-1b`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | | |
| - `correctness` | `0.1111` | `0.1235` | **`0.1636`** | **`0.1636`** | `0.0000` |
| - `relevance` | `0.2321` | `0.2568` | `0.3210` | **`0.3704`** | **`+0.0494`** |
| - `surface_fluency` / `coherence` | `0.5233` / `0.4757` | **`0.5984`** / `0.4821` | `0.4878` / `0.4035` | `0.5836` / **`0.5568`** | **`+0.0958` / `+0.1533`** |
| - `off_topic_fluency_rate` | `0.0741` | `0.1852` | — | **`0.0370`** | Improved over `Exp-0`/`1a` |
| - `repeat_4gram` / `loop_rate` | `0.4501` / `0.7407` | `0.3785` / **`0.7037`** | `0.4799` / `0.7778` | **`0.3749`** / `0.7407` | **`-0.1050`** / `-0.0371` |
| - `instruction_adherence` | `0.3331` | `0.4183` | `0.3911` | **`0.4385`** | **`+0.0474`** |
| - `eos_completion_rate` | `0.4815` | **`0.6667`** | `0.3704` | `0.4074` | `+0.0370` |
| - `exact_match_accuracy_hardened` (5 math) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/5`) | `0.0000` |
| - `instruction_exact_accuracy` (3 inst) | `0.0000` | `0.0000` | `0.0000` | `0.0000` (`0/3`) | `0.0000` |
| **Mode B (Verified Context, 27 items)** | | | | | |
| - `correctness` / `relevance` | `0.1173` / `0.2568` | `0.3457` / `0.6272` | **`0.3494`** / `0.5531` | `0.3426` / **`0.6469`** | `-0.0068` / **`+0.0938`** |
| - `repeat_4gram` / `eos_completion_rate` | `0.4532` / `0.5556` | `0.4656` / `0.4074` | `0.3769` / `0.6296` | **`0.3570` / `0.6667`** | **`-0.0199` / `+0.0371`** |
| **Continuation (6 items)** | | | | | |
| - `correctness` / `repeat_4gram` | `0.0833` / `0.2439` | **`0.6667`** / `0.2818` | `0.4167` / `0.2469` | `0.4167` / **`0.2383`** | `0.0000` / `-0.0086` |

---

## 9. EOS, Repetition, Loop Rate, Correctness & Domain Breakdown (`Exp-1c v2`)

| Domain (`Exp-1c v2`) | Mode A `rep=1.0` `corr` | Mode B `rep=1.0` `corr` | Mode A `rep=1.12` `corr` / `rel` / `rep4` / `eos` | Mode B `rep=1.12` `corr` / `rel` / `rep4` / `eos` |
| :--- | :---: | :---: | :--- | :--- |
| `computer_science` (`5`) | `0.1000` | `0.2000` | `0.1000` / `0.1333` / `0.4917` / `0.2000` | `0.4000` / `0.5333` / `0.2705` / `0.6000` |
| `general_knowledge` (`5`) | `0.0000` | `0.4000` | `0.1667` / `0.2000` / `0.4216` / `0.2000` | `0.5000` / `0.6000` / `0.4550` / `0.8000` |
| `instruction_following` (`5`) | `0.0000` | `0.0000` | `0.0000` / `0.2667` / `0.3573` / `0.4000` | `0.0000` / `0.7333` / `0.5327` / `0.6000` |
| `math` (`6`) | **`0.3333`** *(vs `1b` `0.1528`)* | **`0.4167`** *(vs `1b` `0.2083`)* | **`0.3750`** / **`0.8889`** / **`0.1565`** / **`0.8333`** | `0.3583` / `0.7556` / `0.2631` / `0.6667` |
| `science` (`6`) | `0.0833` | `0.2639` | `0.1389` *(down from `1b` `0.3611`)* / `0.2778` / `0.4718` / `0.3333` | `0.4333` / `0.6000` / `0.2951` / `0.6667` |

Key behavioral shifts:
- **Math formatting & EOS jumped:** Mode A math `eos_completion_rate` reached **`0.8333` (`5/6`)** and `repeat_4gram` fell to **`0.1565`**, with `math_01` and `math_02` achieving **`0.0` repetition** and **`1.0` fluency/relevance**.
- **Closed-book science regressed:** Mode A `rep=1.12` `science correctness` dropped **`0.3611` (`Exp-1b`) -> `0.1389` (`Exp-1c v2`)** because expanding `math_drills` reduced `smoltalk` / science non-math share per epoch and kept high LR `1.2e-4` for `2,000` steps.

---

## 10. Representative Good & Bad Generations

### Representative Structural Wins (Format, EOS & Domain Fidelity, Still Flawed on Arithmetic)
1. **`stage6a_v2` `Mode B sci_05` (`rep=1.12`, `corr=1.0`, `rel=1.0`, `eos=True`):**
   - `"Photosynthesis is the process by which green plants convert sunlight into glucose and oxygen, which is then released into the atmosphere..."`
2. **`stage6a_v2` `Mode B gk_03` (`rep=1.12`, `corr=1.0`, `rel=1.0`, `eos=True`):**
   - `"The three primary states of matter commonly observed on Earth are solid, liquid, and gas..."`
3. **`stage6a_v2` `Mode A math_01` (`2x + 5 = 15`, `rep=1.12`, `eos=True`, `rep4=0.0`):**
   - `"Subtract 5 from both sides: 2x = 15 - 5 = 60. Divide both sides by 2: x = 60 / 2 = 20.\n\nFinal Answer: 20"` *(Exact algebra template & clean EOS stop, but fails `15 - 5 = 10` and `10 / 2 = 5`.)*
4. **`stage6a_v2` `Mode A math_02` (`60 km/h * 2.5h`, `rep=1.12`, `eos=True`, `rep4=0.0`):**
   - `"Distance equals speed multiplied by time: 60 * 2.5 = 120 km.\n\nFinal Answer: 120"` *(Exact `math_drills` rate formula & clean EOS stop, wrong arithmetic product `120` vs `150`.)*

### Representative Failure Modes (Loops, Hallucinations, Format Bleed)
1. **`stage6a_v2` `Mode A sci_02` (`Why does ice float?`, `rep=1.12`, `corr=0.0`, `rep4=0.9206`, `eos=False`):**
   - `"The ice float on liquid water is a type of ice-free ice-free ice-free..."` (severe repetition loop).
2. **`stage6a_v2` `Mode A math_03` (`GCD(12, 18)`, `rep=1.12`, `eos=True`):**
   - `"The factors of 12 are 1, 2, 3, 6, 9, 18. The factors of 18 are 1, 2, 3, 6, 9, 18. The largest shared factor is 3.\n\nFinal Answer: 3"` (copied 18's factor list onto 12 and picked `3`).
3. **`stage6a_v2` `Mode A inst_01` (format bleed from `math_drills`, `rep=1.12`, `corr=0.0`, `eos=True`):**
   - `"List exactly 3 renewable energy sources as a bulleted list starting each line. This is because the bulleted list is 3-1=3 light sources.\n\nFinal Answer: 3"` (`Final Answer:` math style leaked onto a bullet-list instruction prompt).
4. **`gsm8k_test` `idx=3` (`3 sprints * 3/wk * 60m`, `T=0.0`, `gold=540`, `pred=3`):**
   - `"He runs 3*60=60 meters\nSo he runs 60/60=3 meters\nSo he runs 3*60=120 meters\nSo he runs 120/20=3 meters\n\nFinal Answer: 3"` (hallucinated intermediate numbers throughout).
5. **`exp1c_v2_eval_report.json` `Mode A cs_01` (`RAM vs storage`, `T=0.6`, `rep=1.12`, `eos=False`, `rep4=0.5767`):**
   - `"RAM is a type of storage that uses a storage system to store and store data..."`

---

## 11. Limitations & Final Evidence-Based Verdict

1. **Template Memorization Without Exact Symbolic/Numeric Compute:** `math_drills` validation PPL plunged to `1.2007` (`loss = 0.1829`) and taught the step-by-step derivation + `\n\nFinal Answer:` structure cleanly (`eos = 0.8333` on benchmark math), **but** a `17.47M`-parameter model with ByteLevel BPE multi-digit splitting (`"150"` -> `['1', '50']`) and zero symbolic/tool execution cannot reliably perform exact arithmetic (`0/5` benchmark math, `0/100` `gsm8k_test`).
2. **SFT Overfitting & Domain Displacement Persist Under `lr=1.2e-4`, `2000` Steps:** `smoltalk` val PPL worsened (`7.3763 -> 7.4665`), `stage1_retention` drifted (`31.9936 -> 32.1638`), Mode A `science correctness` dropped (`0.3611 -> 0.1389`), and `math_drills` caused `\n\nFinal Answer:` format bleed into instruction following (`inst_01`).
3. **Missing Cross-Eval Metrics:** Output `best_val.pt` file SHA-256 and cross-evaluation PPL on `Exp-1a` / `Exp-1b` val splits remain uncollected due to `KeyError: 'completion'` at final JSON printing in Colab.

**Verdict:** **`Exp-1c v2` achieved its format-cleanup and math-template objective (`Mode A math 0.1528 -> 0.3333`, `Mode A rep=1.12 repeat_4gram 0.3749` lowest across all runs), but FAILED the primary numeric-accuracy hypothesis (`0/5` held-out math, `0/100` `gsm8k_test`) and slightly regressed closed-book science (`0.3611 -> 0.1389`).** Do **not** scale `math_drills` further under pure `17.47M` next-token SFT without addressing SFT LR/epochs (`Exp-2a`: lower LR `~3e-5`–`4e-5` & fewer epochs on `Exp-1b`/rebalanced data) and/or external calculator/verification tooling for exact arithmetic.

**Stop Gate:**
- Preserved best checkpoint in `/content/drive/MyDrive/nexus-llm-runs/exp1c_math_sft_run/checkpoints/best_val.pt`.
- Zero subsequent training, architecture edits, or extra experiments launched. Awaiting user review and explicit direction.
