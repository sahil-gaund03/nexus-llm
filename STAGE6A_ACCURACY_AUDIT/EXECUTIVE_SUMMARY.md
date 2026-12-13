# Milestone 6A — Executive Summary (`EXECUTIVE_SUMMARY.md`)

**Milestone:** 6A — Accuracy Recovery & Stage-3 Diagnostic Audit (`nexus-20m`, `17,465,088` parameters, run `nexus-20m-stem-sft-v3`)  
**Status:** Read-only diagnostic audit and independent technical review (`INDEPENDENT_REVIEW.md`) complete. **Zero** repository source files, configs, datasets, tokenizers, or checkpoints were modified, and **zero** training, ONNX export, or UI builds were started.

---

## 1. Audit Synthesis Across All Four Specialist Reports & Independent Review

Stage-3 (`nexus-20m-stem-sft-v3`) resolved Stage-2's mechanical defects: `sft_val.jsonl` has zero `stem_replay` leakage (`0` vs `172`), `format_sft_prompt` is `ByteLevel` seam-invariant, `SFTDataset` preserves `<|eos|>` on 100% of kept rows (`<= 513` tokens, `drop_truncated=True`), right-padding causes `0.0` leakage, AdamW deduplicates tied weights cleanly, and `cmd_train`/`cmd_evaluate` agree identically on `val_loss=1.4791` (`ppl=4.3891`).

Four independent specialist audits and `INDEPENDENT_REVIEW.md` establish why Stage-3 still fails on science, math (`gsm8k_test = 2/100`), CS, instruction following, repetition (`repeat_4gram=0.7619`/`0.9206`), EOS stopping (`eos=False`), grounded relevance (**4/10** logged collisions), and Stage-1 validation drift (`ppl 19.30 -> 28.63`):

| Audit Area | Key Confirmed Findings | Primary Evidence |
| :--- | :--- | :--- |
| **1. Dataset Quality (`DATASET_QUALITY_AUDIT.md`)** | `smoltalk` supplies `82.58%` of val tokens (and a val-extrapolated `~77.1%` est. of train tokens, assuming `~175` tok/ex `stem_replay`) with verbose college/Magpie prose (`data-analysis`, multi-word filler, un-fenced raw code, turn-1 follow-ups); `1,997` `smoltalk` rows attach unverified BM25 `Context:` to ungrounded answers; `gsm8k` (`~16.7%` est. tokens) deletes solitary `<<calc>>` steps with zero 1-step algebra drills; `decontaminated=0` misses `gsm8k_test`, Stage-1 `val`, and `6/6` paraphrases; `stem_replay` draws 100% from `openstax` head. | `nexus/data/sft.py`, `prepare_sft.py`, `nexus_20m_stem_sft_v3_report.json`, `.venv` probes |
| **2. Training Pipeline (`TRAINING_PIPELINE_AUDIT.md`)** | Full-weight SFT (`17.47M`) for `3.35` epochs at `lr=1.2e-4` (`2.4x` Stage-1's terminal `5e-5`) with `6.3%` replay and `sft_val`-only checkpoint selection drove **`+48.3%` Stage-1 distribution/representation drift (`ppl 19.30 -> 28.63`) and likely forgetting** (pending `Exp-0` Stage-1 Q&A baseline). `~0.56%` `<|eos|>` density is `1/177.5` of average length (weight stays `1.0x`), while `1,200` `stem_replay` rows terminate `900`-char fragments with `<|eos|>`; val exhibits `65.32%` masked compute (train density val-extrapolated). | `configs/training_20m_sft_v3.yaml`, `nexus/training/train.py`, `nexus_20m_stem_main_report.json` |
| **3. Grounded Context & Retrieval (`RETRIEVAL_CONTEXT_AUDIT.md`)** | `BM25PassageRetriever.from_jsonl` reads only `15k` (train) / `25k` (eval) sequential Stage-1 lines (`0% fineweb-edu`, `[:2]` opening paragraphs only); `_tokenize_terms` drops 1-char math tokens (`x`, `5`, `2.5`) and omits framing stopwords (`difference`, `between`, `solve`, `weeks`); `cmd_evaluate` sets `min_matched_terms=2, min_score=0.0` across all prompts including math—causing the **4/10 logged Stage-3 collisions** (plant nutrients, Mars watercourses, capacitors, quadratic formula), while a synthetic ~45-doc local fixture (`score=5.41..8.91`) demonstrates a 5th dark-closet/plant-regression collision vulnerability. | `nexus/retrieval.py`, `scripts/run_training.py`, `ORIGINAL_REQUEST.md:21`, `docs/EXPERIMENT_LOG.md:20`, local BM25 fixture |
| **4. Evaluation & Generation (`EVALUATION_GENERATION_AUDIT.md`)** | `docs/EXPERIMENT_LOG.md:20` claims `no_repeat_ngram_size=3` resolved looping, yet `no_repeat` has `0` occurrences in `generate.py`; flat `torch.unique` `rep_penalty=1.12` sustains greedy 3–4-gram loops initiated at `1.0`; `cmd_evaluate` mixes suites, hides hardcoded decoding overrides, pools grounded/ungrounded `smoltalk`, and lacks a Stage-1 vs Stage-3 Q&A/GSM8K baseline; `extract_numeric_final_answer` fails `10/17` edge cases (`7/17` repo vs `17/17` hardened including `5/2`). | `nexus/evaluation/generate.py`, `evaluate.py`, `benchmark_local_verification.json` (`stage6a_v2`) |

---

## 2. Isolated 5-Domain Diagnostic Benchmark Status (`stage6a_v2`)

An isolated, read-only, adversarially hardened evaluation harness is ready under `STAGE6A_ACCURACY_AUDIT/benchmark/`:
- **Suite (`diagnostic_benchmark.json`, `stage6a_v2`):** `27` Q&A/instruction items across **5 domains** (`math`: 6, `science`: 6, `computer_science`: 5, `general_knowledge`: 5, `instruction_following`: 5) + `6` `STAGE1_CONTINUATION_PROMPTS`, strictly separated into **Mode A (Closed-book)** and **Mode B (Verified Relevant-Context-Assisted)** with prompt-echo terms excluded from `relevance_terms` and `>= 3` distinct energy sources required in `inst_01`.
- **Scorer (`run_diagnostic_benchmark.py`):** Evaluates all 7 metrics (`correctness`, `relevance`, `surface_fluency` + bounded `coherence`, BPE-aligned `repeat_4gram`, `instruction_adherence` without bare `=`, `eos_completion_rate`, and `exact_match_accuracy` strictly separating 5 math numeric items from 3 instruction exact-value items, using both repo and `17/17` hardened `Decimal`/`Fraction` extractors).
- **Local Verification (`benchmark_local_verification.json`):** Confirmed `7/17` vs `17/17` GSM8K extractor edge cases (`5/2` supported), flat-penalty greedy loop persistence (`repeat_4gram=0.9231`, `eos=False`), end-to-end fixture execution, and **`5/5` adversarial scorer checks (`scorer_adversarial_checks.passed == true`)**. *(Live `best_val.pt` checkpoint evaluation is Drive-gated and awaits `Exp-0`.)*

---

## 3. Top Three Confirmed Root Causes (`Q12`)

1. **Training Data & Grounding Contamination (`smoltalk` `82.58%` val / `~77%` est. train dominance & `data-analysis` complexity + `1,997` unverified BM25 `Context:` pairs + missing 1-step math/algebra scaffolding):** Corrupts closed-book STEM facts, math, instruction adherence, and `Context:` conditioning simultaneously.
2. **Stage-1 Distribution/Representation Drift & Likely Forgetting (`ppl 19.30 -> 28.63`, `+48.3%`) Under Unanchored `3.35`-Epoch Full-Weight SFT (`lr=1.2e-4`, `sft_val`-only selection):** Shifts/erodes pre-trained Stage-1 STEM representations while monotonically selecting the maximally drifted step-2000 checkpoint.
3. **Broken Retrieval Corpus/Gate & Decoding/Evaluation Misalignment (`0% fineweb-edu` in `15k/25k` sequential BM25, `min_score=0.0`, flat `rep_penalty=1.12`, missing `no_repeat_ngram_size`, no identical Stage-1 baseline):** Drives off-topic RAG hijacking (`4/10` logged collisions), sustains greedy loops, and obscures true capability deltas.

---

## 4. Ranked Single-Variable Improvement Plan Summary (`Exp-0` -> `Exp-5`)

1. **`Exp-0` (Zero-Training Baseline — Immediate First Step):** Run `run_diagnostic_benchmark.py` (`stage6a_v2`) on Drive Stage-1 & Stage-3 `best_val.pt` (`rep_penalty=1.0` & `1.12`), hardened `gsm8k_test`, and read-only Drive JSONL telemetry (`smoltalk` categories, solitary `<<calc>>` rate, grounded overlap, `train_tokens_by_source`).
2. **`Exp-1a` (Zero-Code-Change Grounding Isolation — Next Training Experiment):** Rebuild `edu-sft-v3` with **`--grounded-fraction 0.0` ONLY** (`scripts/prepare_sft.py:22`), keeping `sft.py`, `smoltalk`/`gsm8k`/`stem_replay`, Stage-1 init, and `training_20m_sft_v3.yaml` 100% unchanged.
3. **`Exp-1b` (`smoltalk` Curation, Token Balance `<=50%` & Question-Only Decontam):** From `Exp-1a`, drop `data-analysis`/raw code/multi-word filler/trailing-`?`, set `shuffle_buffer_size >= 5000`, cap `smoltalk <= 50%` train tokens (thresholds tuned from `Exp-0`), canonicalize `q_key` dedup, and restrict decontamination strictly to `q_key` (`SFT_QA_PROMPTS` + `gsm8k_test`).
4. **`Exp-1c` (Math Curriculum & `<<calc>>` Fix):** From `Exp-1b`, preserve solitary `<<expr=val>>` steps and add disjoint 1–2 step arithmetic/algebra drills (`Final Answer: N`).
5. **`Exp-2a` (SFT Optimization / Retention Anchoring):** Keep `Exp-1c` dataset fixed; tune LR (`4e-5`), horizon (`1.5–2.0` epochs, token-normalized `grad_accum=2`), `<|eos|>` weight `1.0x`, and retention-gated selection (`stage1_retention ppl <= 22.0`). *(Optional **`Exp-2b`**: only expand `stem_replay` to `15–20%` multi-source complete passages preserving `SFTDataset` `<|eos|>` if `Exp-2a` misses the retention gate.)*
6. **`Exp-3a` (Positive Verified Mode B Grounding):** Add curated, answer-verified `(Context, Q, Grounded A)` triples tagged `"smoltalk_grounded"` on top of the best closed-book baseline. *(Optional **`Exp-3b`**: `0–5%` abstention only if needed alongside `Exp-4`.)*
7. **`Exp-4` (Retrieval Upgrade — Zero Retraining):** Curated full-corpus STEM KB (`fineweb-edu` included), fixed tokenization/stemming/bigrams/stopwords, calibrated `min_score` + `min_coverage >= 0.50` (`ctx=None` fallback), and math RAG exclusion (CPU sub-ablations reported separately).
8. **`Exp-5` (Inference Decoding Guardrail — Zero Retraining):** Explicit `no_repeat_ngram_size=4` / frequency penalty + `effective_max_new` bound evaluated against `rep_penalty=1.0`, gated strictly on zero `math`/`gsm8k_test` regression.

---

## 5. Six Closing Decision Answers

1. **What is actually wrong?** Low `sft_val` loss (`1.4791`) masks generative failure across closed-book science/CS/instructions, `2%` GSM8K exact match, `2x + 5 = 15` algebra errors, infinite greedy 4-gram loops (`eos=False`), `4/10` logged off-topic BM25 `Context:` collisions, and `+48.3%` Stage-1 validation drift (`ppl 19.30 -> 28.63`).
2. **Why it is happening?** Not due to broken masking, prompt seams, or missing `<|eos|>` in Stage-3 rows, but due to: (a) `~76.7%–77.1%` est. verbose `smoltalk` token dominance + `1,997` unverified `Context:` pairs + zero 1-step math scaffolding; (b) unanchored `3.35`-epoch full-weight SFT at `lr=1.2e-4` driving Stage-1 drift and likely forgetting; and (c) truncated `0% fineweb-edu` BM25 retrieval (`min_score=0.0`), flat `rep_penalty=1.12` sustaining loops initiated at `1.0` (with unimplemented `no_repeat_ngram_size`), and missing Stage-1 baselines.
3. **What should be fixed first?** Run **`Exp-0`** (zero-training Drive baseline + JSONL audit) first, then run **`Exp-1a`** (`--grounded-fraction 0.0` only) before progressing cleanly one variable at a time through `Exp-1b`, `Exp-1c`, `Exp-2a`/`2b`, `Exp-3a`/`3b`, `Exp-4`, and `Exp-5`.
4. **What should NOT be changed?** Do **not** alter `nexus-20m` architecture (`17.47M` params, `512` context, `8k` vocab), Stage-1 weights, tokenizer `ae748482...`, `format_sft_prompt`, `SFTDataset` `-100` masking / `drop_truncated=True` (`<=513` `<|eos|>`) / right-padding isolation, `<|eos|>` `1.0x` loss weight, or AdamW weight-tying deduplication.
5. **Exact next experiment to run:** **`Exp-0`** (zero-training Drive evaluation on Stage-1 & Stage-3 `best_val.pt` at `rep_penalty=1.0` + Drive JSONL audit), followed immediately by **`Exp-1a`** (`prepare_sft.py --grounded-fraction 0.0` under unchanged `configs/training_20m_sft_v3.yaml`) as the next training run.
6. **How we will prove that the next checkpoint is better:** Require simultaneous wins over `Exp-0` baselines on `run_diagnostic_benchmark.py` (`stage6a_v2`, `T=0.0, rep_penalty=1.0`) across all 5 domains (backed by human rubric inspection), `eos_completion_rate >= 0.90`, `repeat_4gram <= 0.05` (`loop_rate == 0.0`), solved 1–2 step algebra & higher `17/17`-hardened `gsm8k_test` exact match, `stage1_retention ppl <= 22.0`, and Mode B `>=` Mode A with `0/5` off-topic retrieval collisions.

---

## 6. Stop & Await Approval Notice

**HOLD / AWAITING EXPLICIT APPROVAL:** Per Milestone 6A strict read-only audit rules, no source code, dataset builders, configs, training runs, ONNX exports, or React builds have been modified or executed. `Exp-0` (read-only Drive evaluation) and `Exp-1a` through `Exp-5` are paused pending explicit user/lead approval.
