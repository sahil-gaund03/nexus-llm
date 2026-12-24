# NEXUS Gen-0 — Phase 3.4: Controlled Decoding Experiments

**Date:** 2026-12-24  
**Model:** `Exp-1b` (`model_kv_fp32_exp.onnx`, weights & worker untouched)  
**Dataset:** Identical `PHASE3_4_EVAL/benchmark_30.jsonl` (`30` questions)  
**Full Outputs & Configs:** `PHASE3_4_EVAL/results.jsonl` (`510` records)  
**PRNG:** Deterministic `mulberry32` seeded per question (`42 + i*17`) for reproducible sampling sweeps.  
**Important:** `no_repeat_ngram_size` was tested **only inside the offline eval script**; `web/src/inference/worker.ts` was not modified.

---

## 1. Summary Table (One-Parameter-at-a-Time Sweeps)

| Group | Experiment ID | T | top-K | rep | no-rep n | max tok | Corr | Rel | Coh | Inst | Rep | **Total /10** | r4g | Loop % | EOS % | Avg tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | `baseline_chat_ui` | 0.0 | — | 1.12 | 0 | 128 | 0.47 | 1.43 | 0.73 | 0.90 | 0.13 | **3.67** | 0.371 | 93% | 7% | 125.0 |
| Baseline | `baseline_greedy` | 0.0 | — | 1.00 | 0 | 128 | 0.47 | 1.43 | 0.23 | 0.90 | 0.03 | **3.07** | 0.596 | 97% | 10% | 126.6 |
| Temperature | `temp_0.2` | 0.2 | — | 1.12 | 0 | 128 | 0.50 | 1.43 | 0.87 | 0.87 | 0.27 | **3.93** | 0.330 | 87% | 13% | 120.8 |
| Temperature | `temp_0.4` | 0.4 | — | 1.12 | 0 | 128 | 0.47 | 1.37 | 1.23 | 0.87 | 0.53 | **4.47** | 0.172 | 73% | 17% | 118.6 |
| Temperature | `temp_0.6` | 0.6 | — | 1.12 | 0 | 128 | 0.77 | 1.57 | 1.50 | 1.00 | 1.00 | **5.83** | 0.079 | 50% | 13% | 121.6 |
| Temperature | `temp_0.8` | 0.8 | — | 1.12 | 0 | 128 | 0.60 | 1.47 | 1.77 | 1.07 | 1.53 | **6.43** | 0.024 | 23% | 30% | 112.4 |
| Top-K | `topk_10_t0.6` | 0.6 | 10 | 1.12 | 0 | 128 | 0.47 | 1.33 | 1.47 | 0.90 | 1.00 | **5.17** | 0.106 | 50% | 20% | 122.6 |
| Top-K | `topk_25_t0.6` | 0.6 | 25 | 1.12 | 0 | 128 | 0.70 | 1.47 | 1.53 | 0.90 | 1.07 | **5.67** | 0.065 | 47% | 10% | 120.9 |
| Top-K | `topk_50_t0.6` | 0.6 | 50 | 1.12 | 0 | 128 | 0.67 | 1.47 | 1.47 | 0.93 | 0.93 | **5.47** | 0.076 | 53% | 20% | 122.5 |
| Rep penalty | `rep_1.05` | 0.0 | — | 1.05 | 0 | 128 | 0.47 | 1.43 | 0.37 | 0.87 | 0.07 | **3.20** | 0.538 | 97% | 0% | 128.0 |
| Rep penalty | `rep_1.20` | 0.0 | — | 1.20 | 0 | 128 | 0.73 | 1.60 | 1.37 | 0.90 | 0.80 | **5.40** | 0.139 | 60% | 23% | 120.9 |
| Rep penalty | `rep_1.30` | 0.0 | — | 1.30 | 0 | 128 | **0.90** | **1.67** | 1.50 | 1.07 | 1.00 | **6.13** | 0.062 | 50% | 20% | 123.2 |
| No-rep n-gram | `ngram_3_rep1.12` | 0.0 | — | 1.12 | 3 | 128 | 0.70 | 1.53 | 2.00 | 1.00 | 2.00 | **7.23*** | 0.000 | 0% | 10% | 123.2 |
| No-rep n-gram | `ngram_4_rep1.12` | 0.0 | — | 1.12 | 4 | 128 | 0.73 | 1.53 | 2.00 | 1.03 | 2.00 | **7.30*** | 0.000 | 0% | 17% | 122.8 |
| No-rep n-gram | `ngram_3_rep1.0` | 0.0 | — | 1.00 | 3 | 128 | 0.77 | 1.53 | 2.00 | 0.93 | 2.00 | **7.23*** | 0.000 | 0% | 10% | 121.4 |
| Max tokens | `max_64` | 0.0 | — | 1.12 | 0 | 64 | 0.53 | 1.43 | 1.23 | 0.90 | 0.83 | **4.93** | 0.213 | 57% | 3% | 63.4 |
| Max tokens | `max_192` | 0.0 | — | 1.12 | 0 | 192 | 0.47 | 1.43 | 0.50 | 1.00 | 0.07 | **3.47** | 0.462 | 97% | 37% | 176.3 |

*\*Headline rubric score warning: `no_repeat_ngram_size` mechanically enforces `r4g=0.000` and `loop=0%`, automatically awarding `2.00/2` on both Repetition and Coherence regardless of factual accuracy. Do **not** read `7.30/10` as factual competence.*

---

## 2. Qualitative Findings by Parameter

1. **Temperature (`0.2 → 0.8`):** Cuts verbatim looping dramatically (`93% → 23%`) and increases EOS slightly (`7% → 30%`), **at the cost of random nonsense words** — e.g., `temp_0.6` on `gk_01` writes `"significant month in Europe, primarily due to the internet"`, and on `inst_02` writes `"Greek words 'jord,' meaning 'kward'"`.
2. **Top-K (`10 / 25 / 50` at `T=0.6`):** Slight differences only (`5.17–5.67/10`); none solve factual accuracy (`gk_01`, `math_02`, `inst_02` still fail).
3. **Repetition penalty (`1.00 → 1.30` greedy):** **Most honest deterministic improvement.** `rep_1.30` achieved the **highest keyword-rubric correctness (`0.90/2`) and relevance (`1.67/2`)** of all 17 experiments while cutting `r4g` from `0.371 → 0.062` and `loop_rate` from `93% → 50%` with **zero sampling randomness**:
   - `sci_01` ("What is photosynthesis?"): `"photosynthesis is a process by which plants convert sunlight into chemical energy, such as carbon dioxide and water vapor. It can be used to produce oxygen in the form of glucose..."` (still swaps CO₂/H₂O role slightly, far cleaner than looping!)
   - `prog_01` ("RAM vs storage"): breaks the `"storage storage storage..."` loop into `"RAM is a type of storage that uses a memory-based memory, which is typically used to store and store data..."` (still imprecise, no longer catastrophic token loop!).
   - `gk_01` & `math_02`: still factually wrong (`"French and English-speaking country"`, `"perfect square trinomial"`).
4. **No-repeat n-gram (`3`, `4`):** Breaks exact phrase repetition cleanly (`0%` 4-gram loops), **but** fails to stop degenerate concept looping (`prog_01` writes `"RAM is a type of storage storage storage storage system that uses a storage storage memory..."`) and leaves factual errors untouched (`gk_01` `"published on July 1, 1859"`).
5. **Max new tokens (`64 / 128 / 192`):** Shorter caps hide late-sequence looping (`max_64` loop `57%` vs `max_192` loop `97%`) but do not improve answer quality.

---

## 3. Honest Conclusions & Options (No Defaults Changed)

- **No decoding setting can fix missing knowledge or weak reasoning.** `gk_01` (`Paris`), `math_02` (`x = 5`), and `inst_02` (`YES`) fail under **every** tested configuration.
- **If a future change is desired (requires explicit approval):** Raising greedy `repetitionPenalty` from `1.12 → 1.25–1.30` (deterministically, with no randomness or worker code changes!) is the cleanest, lowest-risk mitigation against verbatim `"storage storage storage..."` loops — while remaining honest that factual accuracy is fundamentally bounded by the `17.46M` `Exp-1b` checkpoint.
- **For real accuracy improvement:** Requires a separate future training initiative (more parameters, stronger factual/QA pretraining & curated SFT data, EOS calibration) outside Gen-0 v0.1 scope.

**Status:** STOP GATE active. Zero code, worker, model, config, or deployment changes made.
