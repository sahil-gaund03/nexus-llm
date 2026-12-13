# Milestone 6A — Recommended Improvement Plan (`RECOMMENDED_IMPROVEMENT_PLAN.md`)

**Role:** Synthesis Lead — Milestone 6A (Accuracy Recovery & Stage-3 Diagnostic Audit)  
**Target System:** `nexus-20m` (`17,465,088` parameters; `context_length=512`; `vocab_size=8,000` ByteLevel BPE `ae748482...`)  
**Compliance Attestation:** Read-only diagnostic plan incorporating all `INDEPENDENT_REVIEW.md` revisions. Zero repository files, configs, datasets, tokenizers, or checkpoints were modified; zero training runs or builds were initiated. Execution requires explicit approval.

---

## 1. Canonical Reconciled Targets & Pre-Gate Invariants

Before executing any recovery run, the following numeric targets and invariants are reconciled consistently across all Milestone 6A documents:
- **`smoltalk` token budget ceiling:** **`<= 50%`** of supervised training tokens (down from val-extrapolated `~76.7%–77.1%` / `82.58%` val). Exact `max_response_chars` / category filter thresholds are finalized **after** `Exp-0` measures Drive `sft_train.jsonl` category and length percentiles.
- **`<|eos|>` loss weight:** **`1.0x`** (do **not** up-weight `2x–5x`; `~0.56%` density is `1 / 177.5` of average length, and up-weighting risks premature mid-answer truncation).
- **`stem_replay` `<|eos|>` invariant:** **Preserve `SFTDataset`'s `<= 513`-token `<|eos|>` invariant** (`nexus/data/sft.py:429`, `tests/test_sft_pipeline.py:84-86`) by selecting **complete multi-paragraph / full-section Stage-1 passages** rather than truncated `900`-char article openings (or if explicit un-terminated continuation is ever desired later, introduce an explicit `append_eos: bool` schema field rather than violating `SFTDataset` invariants).
- **Question-only decontamination:** Restrict decontamination strictly to **`q_key` / prompt similarity** against **`SFT_QA_PROMPTS` + `openai/gsm8k` `test`**—never purge core STEM concepts (`photosynthesis`, `water cycle`, `algorithm`) from `response` or `stem_replay` using `STAGE1_CONTINUATION_PROMPTS`, and enforce Stage-1 `val.jsonl` split-leakage exclusion (`find_leakage == 0`) on `stem_replay` and `Context:`.
- **Optional abstention share (`Exp-3b`):** **`0–5%`** (minimal/optional only if needed alongside `Exp-4`'s calibrated BM25 confidence gate).
- **Benchmark harness (`stage6a_v2`):** `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py` (`stage6a_v2`) and `diagnostic_benchmark.json` are already hardened (`7/17 -> 17/17` GSM8K extractor including `5/2`, bare `=` removed from math `instruction_adherence`, `inst_01 >= 3` sources, prompt-echo excluded from `relevance_terms`, `off_topic_fluency_flag` bounding `coherence`, BPE `repeat_4gram` alignment, `5/5` adversarial scorer checks passed).

---

## 2. Ranked Intervention Matrix (All 6 Scoring Dimensions)

Every proposed intervention is ranked (`P0`–`P2`) and scored across all six required evaluation dimensions:

| Rank | Intervention | 1. Evidence Strength | 2. Expected Accuracy Improvement | 3. Implementation Difficulty | 4. Compute Requirements | 5. Risk of Damaging Existing Capabilities | 6. Ease of Measuring Success |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1 (`P0`)** | **Zero-Training Drive Baseline & JSONL Telemetry (`Exp-0`)**: Run `run_diagnostic_benchmark.py` (`stage6a_v2`) on Drive Stage-1 & Stage-3 `best_val.pt` (`rep_penalty=1.0` & `1.12`), hardened `gsm8k_test`, and read-only Drive `sft_{train,val}.jsonl` stats. | **Very High** (missing identical baseline & Drive-gated rates verified) | **Baseline Enabler** (separates Stage-1 ceiling vs Stage-3 drift, loop initiation vs sustenance, and empirical Drive prevalence) | **Low** (`stage6a_v2` harness already built & locally verified) | **Negligible** (~2–5 min T4 inference; `0` training) | **Zero** (read-only) | **Very High** (7 metrics across 27 Q&A + 6 cont. items + exact `sft_train` counts) |
| **2 (`P0`)** | **Zero-Code-Change Grounding Isolation (`Exp-1a`)**: Rebuild `edu-sft-v3` with `--grounded-fraction 0.0` ONLY via existing `scripts/prepare_sft.py:22`. | **Very High** (`1,997` unverified pairs & `sft.py:251-265` verified) | **High** (isolates exact Mode A damage caused by noisy `Context:` pairs) | **Very Low** (CLI flag only; `0` code edits) | **Low** (~13 min T4 SFT run, `2,000` steps) | **Very Low** (removes unverified `Context:` noise only) | **Very High** (Mode A 5-domain score & `gsm8k_test` vs `Exp-0`) |
| **3 (`P0`)** | **`smoltalk` Curation, Token Rebalance (`<=50%`) & Question-Only Decontam (`Exp-1b`)**: From `Exp-1a`, drop `data-analysis`/un-fenced code/multi-word filler/trailing-`?`, raise `shuffle_buffer_size >= 5000`, cap `smoltalk <= 50%` train tokens, canonicalize `q_key` dedup, and enforce question-only decontam. | **Very High** (`82.58%` val token share & regex/shuffle/decontam verified; thresholds tuned after `Exp-0`) | **Very High** (fixes science, CS, instruction adherence, and `smoltalk` verbosity dominance) | **Medium** (`nexus/data/sft.py`, `deduplicate.py`, `prepare_sft.py`) | **Low** (~13 min T4 SFT run) | **Low** (guarded by `Exp-0` prevalence stats & question-only decontam) | **Very High** (`train_tokens_by_source` `<=50%`, Mode A 5-domain score) |
| **4 (`P1`)** | **Math Scaffolding & `<<calc>>` Preservation (`Exp-1c`)**: From `Exp-1b`, preserve solitary `<<expr=val>>` steps, unify `Final Answer: N`, and add disjoint 1–2 step arithmetic/algebra drills. | **High** (`7,473 -> 6,883` GSM8K, `<<10+5=15>>` erasure & `2x+5=15` failure verified; `<<calc>>` rate measured in `Exp-0`) | **High for Math** (bridges `2x+5=15` & short arithmetic; modest gain on multi-step GSM8K) | **Medium** (`clean_gsm8k_answer` + disjoint drill generator) | **Low** (~13 min T4 SFT run) | **Low** (templates kept disjoint from `math_01..06` & `gsm8k_test`) | **Very High** (`math` EM + hardened `gsm8k_test` EM) |
| **5 (`P1`)** | **SFT Optimization & Retention Anchoring (`Exp-2a`, optional `Exp-2b`)**: Keep `Exp-1c` dataset fixed; tune LR (`4e-5`), horizon (`1.5–2.0` epochs, token-normalized `grad_accum=2`), retention-gated selection (`ppl <= 22.0` or `Exp-0`-calibrated gate). Only run `Exp-2b` (`15–20%` multi-source complete-passage `stem_replay`) if `Exp-2a` misses retention gate. | **Very High** (`19.30 -> 28.63` PPL drift & `2.4x` Stage-1 terminal LR verified) | **High** (prevents knowledge drift while preserving Q&A alignment) | **Low–Medium** (new YAML + retention gate & token-weighted `grad_accum` in `train.py`) | **Low** (~8–12 min T4 SFT run) | **Low** (watched against underfitting via `sft_val` & Mode A score) | **Very High** (`stage1_retention` PPL + Mode A `science`/`gk` correctness) |
| **6 (`P1`)** | **Verified Mode B Grounding (`Exp-3a`, optional `Exp-3b` `0–5%` Abstention)**: Add curated answer-verified `(Context, Q, Grounded A)` triples tagged `"smoltalk_grounded"`, and optionally `0–5%` abstention only if `Exp-4` BM25 gating needs LM fallback. | **Very High** (`sft.py:251-265` & DNA vs 4/10 logged collisions) | **High for Mode B** (restores faithful context reading without Mode A regression) | **Medium–High** (curating/entailment-verifying Mode B triples) | **Low** (~10–13 min T4 SFT run) | **Low–Medium** (isolated Mode A vs Mode B eval prevents hidden regression) | **Very High** (Mode B Oracle-Context faithfulness vs Mode A parity) |
| **7 (`P1`)** | **Retrieval Corpus, Tokenizer & Gate Upgrade (`Exp-4`)**: Curated full-corpus STEM KB (including `fineweb-edu` + body chunks, deduped), fixed `_tokenize_terms`/stopwords/stemming/bigrams, calibrated `min_score` + `min_coverage >= 0.50`, math RAG exclusion (with CPU sub-ablations). | **Very High** (reproduced 4 logged + 1 synthetic collision patterns locally) | **Very High for End-to-End RAG** (eliminates off-topic Mars/capacitor/quadratic/plant-nutrient attachments) | **Medium** (`nexus/retrieval.py` + `run_training.py`) | **Zero training** (~1–2 min CPU index build & eval) | **Very Low** (falls back cleanly to `ctx=None` Mode A) | **Very High** (`0/4+` collision probes, `>=85%` Recall@1 on 20-query STEM KB) |
| **8 (`P1`)** | **Inference Decoding Guardrail (`Exp-5`)**: Add explicit optional `no_repeat_ngram_size=4` / frequency penalty + `effective_max_new` window bound in `generate.py`, evaluated against `rep_penalty=1.0` & gated on zero `math`/`gsm8k_test` regression. | **High** (flat `1.12` loop `0.9231` & missing `no_repeat` verified) | **Medium–High for Generation Stability** (eliminates residual loops safely; does not create new knowledge) | **Low** (`nexus/evaluation/generate.py`, `run_training.py`) | **Zero training** (~2 min eval inference) | **Low–Medium** (gated strictly on zero `math`/`gsm8k_test` EM drop vs `1.0`) | **Very High** (`repeat_4gram <= 0.05`, `eos_completion_rate >= 0.90`, `math` EM parity) |
| **9 (`P2`)** | **Dynamic Batch Padding / Compute Efficiency**: Per-batch `max_valid_len` padding (`collate_fn`) + active supervised `tokens_per_sec` logging. | **High** (`65.32%` val masked compute measured) | **Indirect** (~40–55% faster T4 runs with zero mathematical change) | **Low** (`sft.py` / `run_training.py`) | **Saves ~40–55% GPU time** | **Zero** (verified right-padding `0.0` isolation) | **Very High** (`<1e-6` loss parity test vs fixed-512) |

---

## 3. Staged Single-Variable Controlled Experiment Sequence (`Exp-0` -> `Exp-5`)

**Experimental Discipline:** Every step isolates **strictly ONE major variable** relative to its immediate predecessor. All training experiments (`Exp-1a`–`Exp-3b`) initialize from Stage-1 `nexus_20m_main_run/checkpoints/best_val.pt` (`seed=42`) and keep `Exp-0`'s diagnostic benchmark (`rep_penalty=1.0`) as the unmasked truth metric.

---

### `Exp-0`: Zero-Training Drive Baseline & JSONL Artifact Audit *(Immediate First Step)*
1. **Hypothesis:** Stage-3 `best_val.pt` improved Q&A format adherence over Stage-1 `best_val.pt` but drifted on Stage-1 STEM knowledge (`ppl 19.30 -> 28.63`), while raw greedy (`rep_penalty=1.0`) already initiates loops that `rep_penalty=1.12` sustains; meanwhile, Drive JSONLs contain measurable `smoltalk` category skew and off-topic `1,997` grounding pairs.
2. **Single major variable being changed:** **None (zero-training read-only evaluation & JSONL audit)**.
3. **Baseline checkpoint:** Stage-1 `nexus_20m_main_run/checkpoints/best_val.pt` vs. Stage-3 `nexus_20m_sft_v3_run/checkpoints/best_val.pt` (plus Stage-3 `step_*.pt` if present on Drive).
4. **Dataset version:** Existing Drive `stem_v3_sft_v3_data/sft_{train,val}.jsonl` (`edu-sft-v3`) & `stem_v3_main_data/splits/val.jsonl` (read-only).
5. **Training configuration:** None (`0` training steps).
6. **Evaluation benchmark:** `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py --mode evaluate-checkpoint` (`stage6a_v2`: Mode A 27 items, Mode B Oracle Context 27 items, Continuation 6 items at `T=0.0`, `max_new_tokens=192`, `rep_penalty=1.0` and `1.12`), hardened `gsm8k_test` (`n=100`, logging `eos_completion_rate`, `repeat_4gram`, `final_answer_marker_rate`), plus read-only Drive JSONL audit (`train_tokens_by_source`, `smoltalk` category/filler/code/`?` rates, `1,997` grounded answer-context overlap, solitary `<<calc>>` count, `eval_report.json` completions).
7. **Success criteria:** Quantifies exact Stage-1 vs Stage-3 Q&A/GSM8K delta, loop initiation (`1.0`) vs sustenance (`1.12`), and all Drive-gated dataset rates needed to calibrate `Exp-1b`/`Exp-1c`.
8. **Rollback plan:** Not applicable (read-only evaluation; zero artifacts altered).

---

### `Exp-1a`: Zero-Code-Change Grounding Isolation (`--grounded-fraction 0.0` Only)
1. **Hypothesis:** Removing the `1,997` unverified post-hoc BM25 `Context:` pairs from `edu-sft-v3`—with **zero** code, config, or other dataset changes—will eliminate contradictory `Context:` conditioning and measurably improve Mode A closed-book accuracy and/or coherence.
2. **Single major variable being changed:** **`--grounded-fraction 0.0` ONLY** via existing `scripts/prepare_sft.py:22` (keeping `sft.py`, `smoltalk`/`gsm8k`/`stem_replay` streams, Stage-1 init, and `training_20m_sft_v3.yaml` 100% identical).
3. **Baseline checkpoint:** `Exp-0` Stage-3 `nexus_20m_sft_v3_run/checkpoints/best_val.pt` (trained from Stage-1 `best_val.pt`).
4. **Dataset version:** `edu-sft-v3-no-ground` (`prepare_sft.py --grounded-fraction 0.0`: identical `12,000` `smoltalk`, `6,883` `gsm8k`, `1,200` `stem_replay`, `grounded=0`).
5. **Training configuration:** **Identical** `configs/training_20m_sft_v3.yaml` (`lr=1.2e-4 -> 1.2e-5`, `max_steps=2000`, `bs=32`, `warmup_steps=100`, `weight_decay=0.05`, `seed=42`).
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2`, Mode A + Mode B Oracle Context + Continuation at `T=0.0, rep_penalty=1.0`), hardened `gsm8k_test` (`n=100`), `sft_val` NLL, and `stage1_retention` PPL.
7. **Success criteria:** Mode A `correctness` / `relevance` improves over `Exp-0` Stage-3 with zero degradation in `math` or `eos_completion_rate` (cleanly isolating the causal damage of the `1,997` noisy grounded pairs).
8. **Rollback plan:** Retain `edu-sft-v3` untouched; if `Exp-1a` unexpectedly drops Mode B oracle performance without helping Mode A, record the exact tradeoff before proceeding to `Exp-1b`.

---

### `Exp-1b`: `smoltalk` Curation, Token Rebalancing (`<=50%`) & Question-Only Decontamination
1. **Hypothesis:** Filtering `smoltalk` noise (removing `data-analysis`, multi-line raw code dumps, multi-word filler preambles, and trailing-`?` follow-ups), increasing `shuffle_buffer_size >= 5000`, capping `smoltalk` to **`<= 50%`** of supervised training tokens (with exact `max_response_chars` / filter bounds calibrated from `Exp-0` JSONL percentiles), and hardening canonical `q_key` dedup + **question-only** decontamination will improve closed-book science, CS, instruction adherence, and `eos_completion_rate`.
2. **Single major variable being changed:** **`smoltalk` curation, token balance (`<= 50%`), and question-only dedup/decontam** on top of `Exp-1a` (`grounded=0.0`) — keeping `gsm8k` untouched, `stem_replay` untouched, and `training_20m_sft_v3.yaml` fixed.
3. **Baseline checkpoint:** `Exp-1a` winner checkpoint (run trained from Stage-1 `best_val.pt`).
4. **Dataset version:** `edu-sft-v4-curated-smoltalk` (`grounded=0.0`, `smoltalk <= 50%` of train supervised tokens, `data-analysis`/filler/`?`/raw-code filtered, `shuffle_buffer_size >= 5000`, canonical `q_key` dedup, question-only decontamination against `SFT_QA_PROMPTS` + `gsm8k_test` without purging STEM concepts from `response`/`stem_replay`).
5. **Training configuration:** **Identical** `configs/training_20m_sft_v3.yaml`.
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2`, Mode A + Continuation at `T=0.0, rep_penalty=1.0`), hardened `gsm8k_test` (`n=100`), `train_tokens_by_source` audit, and `stage1_retention` PPL.
7. **Success criteria:** `smoltalk` train supervised token share `<= 50%`; Mode A `science`, `computer_science`, and `instruction_following` `correctness` + `instruction_adherence` improve by `>= +0.15` over `Exp-1a`, and `eos_completion_rate` rises by `>= +0.15` with zero STEM concept starvation.
8. **Rollback plan:** If CS correctness drops due to code filtering or `smoltalk` pruning is too aggressive, restore clean plain-language CS explanations or relax `max_response_chars` using `Exp-0` percentile data.

---

### `Exp-1c`: Math Scaffolding & Solitary `<<calc>>` Fix
1. **Hypothesis:** Preserving non-redundant `<<expr=val>>` calculation steps in `clean_gsm8k_answer`, unifying math output around `Final Answer: N`, and adding concise 1–2 step arithmetic and linear-algebra drills (`ax + b = c`, percentages, GCD, unit conversions) using templates disjoint from benchmark items will fix elementary algebra (`2x + 5 = 15`) and raise `gsm8k_test` exact match.
2. **Single major variable being changed:** **Math split & `clean_gsm8k_answer` curriculum** added on top of `Exp-1b` — keeping `smoltalk` curation, `stem_replay`, and `training_20m_sft_v3.yaml` fixed.
3. **Baseline checkpoint:** `Exp-1b` winner checkpoint (trained from Stage-1 `best_val.pt`).
4. **Dataset version:** `edu-sft-v4-math` (`Exp-1b` + fixed `clean_gsm8k_answer` + ~2k–4k disjoint 1–2 step arithmetic/algebra drills formatted with `\n\nFinal Answer: <N>`).
5. **Training configuration:** **Identical** `configs/training_20m_sft_v3.yaml`.
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2` Mode A at `T=0.0, rep_penalty=1.0`), hardened `gsm8k_test` (`n=100`), and `stage1_retention` PPL.
7. **Success criteria:** Mode A `math` `exact_match_accuracy` reaches `>= 0.50` (`>= 3/5`, including `2x + 5 = 15 -> 5` without overfitting template wording) and `gsm8k_test` exceeds `Exp-1b` (`>= 5/100`), with zero regression in `science` or `instruction_following`.
8. **Rollback plan:** Revert to `Exp-1b` dataset if synthetic drills increase `stage1_retention` drift or force `Final Answer:` onto non-math prompts; reduce synthetic drill count (`4k -> 1.5k`) if template overfitting appears.

---

### `Exp-2a`: SFT Optimization & Retention Anchoring (`training_20m_sft_v4.yaml`)
1. **Hypothesis:** Lowering peak SFT LR (`1.2e-4 -> 4e-5`), shortening horizon (`3.35 -> 1.5–2.0` epochs via token-normalized `grad_accum=2`), and gating checkpoint selection on `stage1_retention` (target calibrated from `Exp-0` Stage-1 vs Stage-3 gap, e.g. `ppl <= 22.0`)—while keeping `<|eos|>` loss weight at **`1.0x`**—will curb Stage-1 distribution drift without underfitting clean Q&A.
2. **Single major variable being changed:** **SFT optimization hyperparameters & retention-gated checkpointing (`training_20m_sft_v4.yaml`)** — keeping the exact `Exp-1c` dataset (`100%` unchanged, no `stem_replay` ratio change).
3. **Baseline checkpoint:** `Exp-1c` winner checkpoint (run initialized from Stage-1 `best_val.pt`).
4. **Dataset version:** **Exact `Exp-1c` `edu-sft-v4-math`** (`0` dataset changes).
5. **Training configuration:** New `configs/training_20m_sft_v4.yaml`: `learning_rate=4e-5`, `min_learning_rate=4e-6`, `gradient_accumulation_steps=2` (valid-token weighted), `max_steps` = `1.5–2.0` epochs, `eval_interval=100`, `<|eos|>` loss weight `1.0x`, checkpoint selection gated on `stage1_retention` PPL + Mode A `run_diagnostic_benchmark.py` score.
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2`, Mode A + Continuation at `T=0.0, rep_penalty=1.0`), hardened `gsm8k_test` (`n=100`), `sft_val` NLL, and `stage1_retention` PPL.
7. **Success criteria:** `stage1_retention` PPL improves from `Exp-1c` (and `28.63`) to **`<= 22.0`** while Mode A overall `correctness`, `math` EM, and `instruction_adherence` equal or exceed `Exp-1c`.
8. **Rollback plan:** If `sft_val` or `math` underfits at `1.5` epochs / `4e-5`, step up to `lr=6e-5` or `2.0` epochs, or keep `Exp-1c` if `Exp-0` revealed Stage-1 itself lacked closed-book STEM facts.

---

### `Exp-2b`: Optional Multi-Source Complete-Passage `stem_replay` Expansion *(Conditional)*
1. **Hypothesis:** *Only if `Exp-2a` fails the `stage1_retention <= 22.0` gate*, expanding `stem_replay` from `1,200` `openstax`-only truncated snippets to `15–20%` of supervised tokens via multi-source reservoir sampling (`openstax`, `khanacademy`, `auto_math_text`, `fineweb-edu`) over **complete multi-paragraph Stage-1 passages** (preserving `\n\n` breaks and `SFTDataset`'s `<|eos|>` invariant) will stabilize retention across all 4 Stage-1 domains without hurting Q&A EOS stopping.
2. **Single major variable being changed:** **`stem_replay` sampling & coverage (`6.3% openstax-only` -> `15–20%` multi-source complete-passage replay)** — keeping `Exp-2a` optimization config and `smoltalk`/`math` splits fixed.
3. **Baseline checkpoint:** `Exp-2a` checkpoint (run initialized from Stage-1 `best_val.pt`).
4. **Dataset version:** `edu-sft-v4-replay` (`Exp-1c` with upgraded multi-source complete-passage `stem_replay`).
5. **Training configuration:** Exact `Exp-2a` `training_20m_sft_v4.yaml`.
6. **Evaluation benchmark:** Identical to `Exp-2a` (`run_diagnostic_benchmark.py`, `gsm8k_test`, `stage1_retention` PPL).
7. **Success criteria:** `stage1_retention <= 22.0` achieved across all Stage-1 domains with `eos_completion_rate` and Mode A `correctness` preserved within `<= 2%` of `Exp-2a`.
8. **Rollback plan:** Skip or revert to `Exp-2a` if `Exp-2a` already meets `stage1_retention <= 22.0` or if higher `stem_replay` induces `prompt=""` essay continuation leaks on Q&A prompts.

---

### `Exp-3a`: Positive Verified Mode B Grounded Q&A Split (`edu-sft-v4-grounded`)
1. **Hypothesis:** Adding curated, answer-verified `(Context <= 450 chars, Question, Grounded Answer)` triples (`~15%` of train, tagged `"source": "smoltalk_grounded"` so Mode A and Mode B validation losses are tracked separately) on top of the best closed-book recipe (`Exp-2a` or `Exp-2b`) will teach faithful `Context:` reading comprehension without degrading Mode A closed-book accuracy.
2. **Single major variable being changed:** **Add verified positive Mode B grounded triples (`"smoltalk_grounded"`)** — keeping the winning `Exp-2` training config and Mode A dataset fixed.
3. **Baseline checkpoint:** Best closed-book checkpoint (`Exp-2a` or `Exp-2b`, initialized from Stage-1 `best_val.pt`).
4. **Dataset version:** `edu-sft-v4-grounded` (best `Exp-2` dataset + curated answer-entailed Mode B triples tagged `"smoltalk_grounded"`).
5. **Training configuration:** Exact winning `Exp-2` YAML config.
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2`) **Mode A (27 items) AND Mode B Oracle-Context (27 items)**, `per_source_validation` separating `smoltalk_grounded` vs `smoltalk_ungrounded`, hardened `gsm8k_test`, and `stage1_retention` PPL.
7. **Success criteria:** Mode B Oracle-Context `correctness` improves by `>= +0.20` over Mode A (and over `Exp-2` Mode B), while Mode A accuracy and `stage1_retention` remain within `<= 2%` / `<= +0.5` PPL of the `Exp-2` baseline.
8. **Rollback plan:** Roll back to `Exp-2` checkpoint (Mode A-only) if Mode B degrades Mode A accuracy by `> 5%`, or halve grounded share (`15% -> 7.5%`).

---

### `Exp-3b`: Optional Minimal Negative-Context Abstention (`0–5%`) *(Conditional)*
1. **Hypothesis:** *Only if `Exp-3a` + `Exp-4` still hallucinates when exposed to borderline/noisy retrieved passages*, adding a minimal `0–5%` explicit negative-context abstention subset (`"The provided context does not contain enough information..."`) will reduce off-topic context hijacking without causing over-abstention on valid contexts.
2. **Single major variable being changed:** **Add `3–5%` explicit negative-context abstention rows** on top of `Exp-3a` — keeping training config and positive splits fixed.
3. **Baseline checkpoint:** `Exp-3a` checkpoint (run initialized from Stage-1 `best_val.pt`).
4. **Dataset version:** `edu-sft-v4-grounded-abstain` (`Exp-3a` + `3–5%` `"grounded_abstain"` rows).
5. **Training configuration:** Exact `Exp-3a` YAML config.
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2` Mode A & Mode B Oracle-Context) + dedicated 10-item **Irrelevant-Context Abstention Probe** + borderline partial-clue sensitivity check.
7. **Success criteria:** Irrelevant-context abstention reaches `>= 70%` while Mode B Oracle-Context `correctness` drops by `<= 3%` (zero over-abstention on relevant contexts) and Mode A holds steady.
8. **Rollback plan:** Omit `Exp-3b` and stay on `Exp-3a` + strict `Exp-4` BM25 gating (`ctx = None` fallback) if over-abstention exceeds `5%` on Mode B Oracle-Context.

---

### `Exp-4`: Retrieval Corpus, Tokenizer & Confidence Gate Upgrade *(Zero Retraining)*
1. **Hypothesis:** Replacing sequential `15k/25k` `[:2]` BM25 indexing and `min_score=0.0` eval attachment with a curated, deduplicated full-corpus STEM KB (including `fineweb-edu` + body chunks), decimal/variable-preserving tokenization, expanded stopwords, stemming/bigrams, calibrated `min_score` + `min_coverage >= 0.50` fallback to `ctx=None`, and math RAG exclusion will eliminate off-topic `Context:` injections at inference.
2. **Single major variable being changed:** **Inference-time retrieval pipeline (`nexus/retrieval.py` + `scripts/run_training.py`)**, evaluated with CPU sub-ablations (Sub-4a: full curated corpus only; Sub-4b: corpus + tokenizer/stemming/bigrams + confidence gate + math exclusion) on frozen `Exp-3` weights.
3. **Baseline checkpoint:** Best `Exp-3` checkpoint (`Exp-3a` or `Exp-3b`, `0` weight updates).
4. **Dataset version:** Curated deduplicated STEM passage KB built across all Stage-1 sources (`openstax`, `khanacademy`, `auto_math_text`, `fineweb-edu score>=3.5`, full-document paragraph chunks).
5. **Training configuration:** None (`0` training steps).
6. **Evaluation benchmark:** `tests/test_retrieval.py` collision suite (the 4 logged Stage-3 collisions + dark-closet probe), 20-query STEM KB Recall@1 / Precision@1, and End-to-End RAG vs Mode A on `run_diagnostic_benchmark.py` (`stage6a_v2`).
7. **Success criteria:** `0/5` off-topic collisions (returning true passages or cleanly abstaining to `ctx=None`), `>= 85%` Recall@1 on the 20-query STEM KB, and End-to-End RAG `correctness >=` Mode A closed-book baseline.
8. **Rollback plan:** Fall back strictly to Mode A (`ctx = None`) in inference/UI whenever retrieval confidence is below calibrated threshold or if End-to-End RAG trails Mode A.

---

### `Exp-5`: Inference Decoding Guardrail (`no_repeat_ngram_size=4` / Frequency Penalty) *(Zero Retraining)*
1. **Hypothesis:** Adding an explicit, documented `no_repeat_ngram_size=4` (or mild frequency-weighted repetition penalty) plus `effective_max_new = min(max_new_tokens, context_length - len(prompt_ids))` at inference will eliminate any residual greedy looping without breaking repeated algebraic/math syntax or masking raw `rep_penalty=1.0` diagnostic telemetry.
2. **Single major variable being changed:** **Inference decoding constraint (`no_repeat_ngram_size=4` / frequency penalty + window bound)** on frozen `Exp-3` weights + `Exp-4` retrieval.
3. **Baseline checkpoint:** Best `Exp-3` checkpoint + `Exp-4` retriever (compared directly against raw `rep_penalty=1.0` on the identical checkpoint).
4. **Dataset version:** None (`0` training steps).
5. **Training configuration:** None (`0` training steps).
6. **Evaluation benchmark:** `run_diagnostic_benchmark.py` (`stage6a_v2`: Mode A, Mode B, Continuation) + hardened `gsm8k_test` (`n=100`) comparing `rep_penalty=1.0` vs `no_repeat_ngram_size=4` (and frequency penalty `alpha=0.15` if needed).
7. **Success criteria:** `repeat_4gram <= 0.05` and `loop_rate == 0.0` across Mode A + Mode B, `eos_completion_rate >= 0.90`, and **`math` + `gsm8k_test` exact-match is `>=` the raw `rep_penalty=1.0` baseline** (proving zero equation breakage).
8. **Rollback plan:** If `no_repeat_ngram_size=4` degrades `math` or `gsm8k_test` by even `1` problem relative to `rep_penalty=1.0`, switch to mild frequency penalty (`alpha=0.15`) or retain `rep_penalty=1.0` if `Exp-1`+`Exp-2` already eliminated loops natively.

---

## 4. What Should NOT Be Changed

Do **not** modify any of the following verified-sound or capacity-fixed system invariants during Milestone 6B accuracy recovery:
1. **Model Architecture & Parameter Budget (`configs/model_nexus_20m.yaml`):** Keep `17,465,088` parameters (`8` layers, `6` heads, `d_model=384`, `d_ff=1536`, `context_length=512`, `vocab_size=8,000`, `weight_tying=true`, `GELU`, `LayerNorm`). Do not scale up the model or retrain Stage-1 from scratch.
2. **Tokenizer (`ae748482...`) & Seam-Invariant Prompt Contract (`format_sft_prompt`):** Keep `"Question: {q}\nAnswer:"` and `"Context: {ctx}\nQuestion: {q}\nAnswer:"` + leading `" "` response prefix (`ByteLevel` seam parity verified `True`).
3. **Verified-Clean `SFTDataset` Invariants (`nexus/data/sft.py`):** Preserve `targets = seq[1:]` shift, `-100` prompt masking, `drop_truncated=True` (`<= 513` span preserving `<|eos|>` — satisfied in `Exp-2b` via complete Stage-1 passages rather than un-terminated snippets), causal attention (`0.0` right-padding leakage), and `stem_replay` exclusion from `sft_val.jsonl`.
4. **AdamW Weight-Tying Deduplication (`nexus/training/optimizer.py`):** Preserve `data_ptr()` parameter deduplication and 2D/1D weight-decay split.
5. **`<|eos|>` Loss Weight (`1.0x`) & Raw Greedy Telemetry (`rep_penalty=1.0`):** Do not up-weight `<|eos|>` cross-entropy `2x–5x`, and always retain unblocked `rep_penalty=1.0` evaluation telemetry alongside any production decoding guardrail.

---

## 5. Six Closing Summary Questions

### 1. What is actually wrong?
Stage-3 (`nexus-20m-stem-sft-v3`) exhibits low validation loss (`1.4791`, `ppl 4.39`) only because `82.58%` of validation tokens come from predictable `smoltalk` boilerplate—while closed-book science/CS facts hallucinate, `gsm8k_test` scores `2%` (`2/100`), basic algebra (`2x + 5 = 15`) fails, open-ended greedy answers enter infinite loops (`repeat_4gram=0.76–0.92`, `eos=False`), grounded Q&A logged **4/10** off-topic contexts (plant nutrition, Mars watercourses, capacitors, quadratic formula), and Stage-1 shard perplexity drifted from `19.30` to `28.63` (`+48.3%`).

### 2. Why it is happening?
Not from broken masking, prompt seams, or missing `<|eos|>` in Stage-3 training rows (all verified clean), but from three compounding failures: (a) **corrupted & imbalanced training data** (`~76.7%–77.1%` est. train tokens from verbose college-level `smoltalk` prose/`data-analysis`/filler, `1,997` post-hoc BM25 `Context:` pairs attached to ungrounded answers, zero 1-step math/algebra scaffolding, and `1,200` `openstax`-only `prompt=""` fragment stops); (b) **unanchored `3.35`-epoch full-weight SFT** at `lr=1.2e-4` (`2.4x` Stage-1's terminal `5e-5`) with `sft_val`-only selection causing `+48.3%` Stage-1 distribution drift and likely forgetting; and (c) **broken retrieval & decoding/eval blind spots** (BM25 indexing `15k/25k` sequential docs with `0% fineweb-edu` and `[:2]` intros, `min_score=0.0` at eval, flat `rep_penalty=1.12` sustaining loops initiated at `1.0`, unimplemented `no_repeat_ngram_size`, `7/17` GSM8K extractor edge failures, and zero Stage-1 vs Stage-3 apples-to-apples Q&A baseline).

### 3. What should be fixed first?
First run **`Exp-0`** (zero-training read-only Drive baseline + JSONL telemetry audit) to establish the exact Stage-1 vs Stage-3 baseline and empirical Drive counts. Next, run **`Exp-1a`** (`prepare_sft.py --grounded-fraction 0.0` ONLY, zero code changes) to isolate the `1,997` noisy grounded pairs before progressing sequentially through `Exp-1b` (`smoltalk <= 50%` curation + question-only decontam), `Exp-1c` (math scaffolding), `Exp-2a`/`Exp-2b` (LR/horizon/anchoring), `Exp-3a`/`Exp-3b` (verified Mode B), `Exp-4` (retrieval), and `Exp-5` (decoding).

### 4. What should NOT be changed?
Do **not** change the `nexus-20m` architecture (`17.47M` params, `512` context, `8k` vocab), Stage-1 base pretraining weights (`nexus_20m_main_run/checkpoints/best_val.pt`), the `ae748482...` tokenizer, `format_sft_prompt` seam-invariant formatting, `SFTDataset` `-100` masking / `drop_truncated=True` (`<=513` `<|eos|>`) / right-padding isolation, `<|eos|>` `1.0x` loss weight, or AdamW weight-tying deduplication.

### 5. The exact next experiment to run
Run **`Exp-0`** (zero-training read-only Drive audit) first, followed immediately by **`Exp-1a`** (`--grounded-fraction 0.0` only under unchanged `configs/training_20m_sft_v3.yaml`) as the exact next training experiment:
```bash
# Exp-0: Immediate Zero-Training Drive Baseline (Stage-1 vs Stage-3, rep_penalty=1.0)
python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --temperature 0.0 --repetition-penalty 1.0 --max-new-tokens 192 \
  --out STAGE6A_ACCURACY_AUDIT/benchmark/stage1_greedy_raw.json

python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_sft_v3_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --temperature 0.0 --repetition-penalty 1.0 --max-new-tokens 192 \
  --out STAGE6A_ACCURACY_AUDIT/benchmark/stage3_greedy_raw.json
```

### 6. How we will prove that the next checkpoint is better?
Never via `sft_val` perplexity alone. A recovery checkpoint (`Exp-1a`–`Exp-3b`) is accepted **only** if it beats the `Exp-0` Stage-1 and Stage-3 baselines simultaneously on:
1. **`run_diagnostic_benchmark.py` (`stage6a_v2`, `T=0.0, rep_penalty=1.0`)**: higher Mode A & Mode B `correctness`, `relevance`, `coherence` (with `off_topic_fluency_rate == 0.0`), and `instruction_adherence` across all 5 domains, backed by human rubric inspection of the 27 completions.
2. **Loop & EOS Telemetry**: `eos_completion_rate >= 0.90` and `repeat_4gram <= 0.05` (`loop_rate == 0.0`) under raw unpenalized greedy decoding (`rep_penalty=1.0`) before any `Exp-5` decoding guardrail.
3. **Math Exact-Match**: solved 1–2 step algebra (`2x + 5 = 15 -> 5`) and higher `gsm8k_test` (`n=100`) exact match reported with the `17/17` hardened `Decimal`/`Fraction` extractor alongside `eos_completion_rate` and `repeat_4gram`.
4. **Stage-1 Retention Gate**: `stage1_retention` perplexity `<= 22.0` (eliminating Stage-3's `19.30 -> 28.63` drift without underfitting Q&A).
5. **Mode A vs Mode B Separation**: Mode B Oracle-Context & End-to-End RAG accuracy `>=` Mode A closed-book accuracy, with `0/5` off-topic retrieval collisions and zero Mode A degradation.
