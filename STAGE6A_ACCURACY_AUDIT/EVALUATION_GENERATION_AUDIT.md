# NEXUS-LLM Milestone 6A — Evaluation & Generation Audit (`EVALUATION_GENERATION_AUDIT.md`)

**Agent:** Agent 4 — Evaluation & Generation Engineer  
**Audited Baseline:** `nexus-20m` (`17,465,088` parameters, Stage-3 SFT `nexus-20m-stem-sft-v3`, commit `1e5c486` / `c30f702`) vs. Stage-1 Base (`nexus-20m-stem-main`, commit `6fa8a1f`)  
**Scope & Read-Only Attestation:** Strictly read-only audit of evaluation, extraction, generation, prompt alignment, and Stage-1 vs. Stage-3 comparability. Zero existing repository files, configs, tokenizers, datasets, or checkpoints were modified, and no training, ONNX export, or React build was started. All new artifacts live solely under `STAGE6A_ACCURACY_AUDIT/`.

---

## 1. Epistemic Boundary: Local Verification vs. Drive-Artifact-Gated Checks

| Artifact / Check | Execution Status | Basis & Exact Scope |
| :--- | :--- | :--- |
| **Evaluation & generation source audit** | **Executed locally** | Full line-by-line inspection of `nexus/evaluation/evaluate.py`, `nexus/evaluation/generate.py`, `nexus/evaluation/perplexity.py`, `nexus/data/sft.py`, `nexus/retrieval.py`, `nexus/model/embeddings.py`, `scripts/run_training.py`, `notebooks/nexus_colab_training.ipynb`, `docs/EXPERIMENT_LOG.md`, and `experiments/logs/*.json`. |
| **GSM8K extractor edge-case verification** | **Executed locally** | `run_diagnostic_benchmark.py --mode self-test` ran 17 edge-case inputs comparing `nexus.evaluation.evaluate.extract_numeric_final_answer` (`7/17` pass) against hardened canonical extraction (`17/17` pass, including reduced fractions `5/2` and inline `x = 5/2`), saved in `STAGE6A_ACCURACY_AUDIT/benchmark/benchmark_local_verification.json`. |
| **Generation loop, penalty & EOS mechanics** | **Executed locally** | `generate_tokens` probed on deterministic in-memory `NexusTransformer` fixtures (`context_length=12` and `256`), proving flat-set `repetition_penalty=1.12` loop persistence (`repeat_4gram=0.9231`, `eos=False`), EOS stopping, `penalty_scope="generated"` vs `"all"`, and context-window slicing (`idx[:, -context_length:]`). |
| **Isolated 5-domain benchmark suite & scorer E2E** | **Executed locally** | Built `STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json` (`stage6a_v2`, 27 Q&A/instruction items across Mode A Closed-book & Mode B Relevant-Context + 6 continuation items) and verified end-to-end execution + 7-metric scoring + 5 adversarial scorer probes (`scorer_adversarial_checks.passed == true`) in `benchmark_local_verification.json`. |
| **Historical Stage-1 / Stage-3 Colab outputs** | **Grounded in repo/prompt logs** | `ORIGINAL_REQUEST.md`, `experiments/logs/nexus_20m_stem_sft_v3_report.json`, `nexus_20m_stem_main_report.json`, and `docs/EXPERIMENT_LOG.md`. |
| **Live checkpoint benchmark scores (`best_val.pt`)** | **Drive-gated (NOT run locally)** | `nexus_20m_main_run/checkpoints/best_val.pt`, `nexus_20m_sft_v3_run/checkpoints/best_val.pt`, `stem_v3_main_tokenizer/tokenizer.json`, and full Drive `eval_report.json` completions reside on Google Drive (`/content/drive/MyDrive/nexus-llm-runs/`) and are absent from `d:\NEXUS-LLM`. No checkpoint outputs were fabricated. |

---

## 2. Detailed Findings (Evaluation & Generation)

### Finding EG-1 — `docs/EXPERIMENT_LOG.md` Claims `no_repeat_ngram_size=3` Resolved Looping, Yet `nexus/evaluation/generate.py` Never Implements It
- **Severity:** **Critical**
- **Evidence:**
  - `docs/EXPERIMENT_LOG.md:20`: `"Evaluation proved two remaining drivers: (1) greedy rep_penalty=1.12 alone still permits 3–4-gram phrase loops (resolved cleanly via no_repeat_ngram_size=3)"`.
  - `nexus/evaluation/generate.py:47-121` (`generate_tokens`): signature and body accept only `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `penalty_scope`, `eos_token_id`, `fallback_start_id`, `seed`. Repository-wide search (`Select-String` across `nexus/**/*.py`, `scripts/*.py`, `tests/*.py`) yields **0 occurrences** of `no_repeat`.
- **Observed behavior:** `no_repeat_ngram_size` does not exist anywhere in the codebase (`nexus/evaluation/generate.py` or `scripts/run_training.py`). Consequently, the Stage-3 evaluation pipeline ran greedy decoding with only `repetition_penalty=1.12` (`run_training.py:317`), producing `repeat_4gram=0.7619` and `0.9206` (`eos=False`) on `"Explain the water cycle."` and `"Why does ice float on liquid water?"` (`ORIGINAL_REQUEST.md:21`). Moreover, if `no_repeat_ngram_size=3` were added as the sole fix without fixing probability calibration, it would block verbatim 3-gram cycles while **masking collapse** as paraphrased semantic drift or breaking legitimate repeated math/formula tokens (e.g., `"= 2 *"`, `"Step 1:"`, repeated variables).
- **Why it matters:** Relying on an unimplemented decoding parameter in project documentation creates false confidence that repetition is solved, while masking the true root cause of greedy attractor collapse and weak `<|eos|>` calibration.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Remove or correct the unverified claim in documentation, keep raw unpenalized/mild-penalized greedy evaluation (`T=0.0, rep_penalty=1.0` and `1.12`) as diagnostic baselines so loops remain observable, and only evaluate an explicit `no_repeat_ngram_size` (e.g., `3` or `4`) as a **reported inference guardrail** paired with unblocked greedy telemetry.
- **Expected impact:** Prevents misleading reporting and ensures evaluation separates model-level attractor collapse from decoding-constraint bandages.
- **Verification test:** Assert `generate_tokens` reports identical metrics with and without any optional n-gram blocking flag, and verify `repeat_4gram` drops only when model training or explicit documented inference flags change.

---

### Finding EG-2 — Flat-Set `_apply_repetition_penalty` Cannot Break Greedy N-Gram Loops Once Cycle Tokens Enter `seen_ids`
- **Severity:** **High**
- **Evidence:**
  - `nexus/evaluation/generate.py:34-43` (`_apply_repetition_penalty`), `nexus/evaluation/generate.py:91-98` (`generate_tokens`).
  - `scripts/run_training.py:310-322, 363-375` (`qa_greedy` and `grounded_samples` hardcode `temperature=0.0`, `repetition_penalty=1.12`, `penalty_scope="generated"`).
  - Local fixture verification (`STAGE6A_ACCURACY_AUDIT/benchmark/benchmark_local_verification.json:157-177`): `flat_penalty_loop_tokens = [10] * 16`, `flat_penalty_repeat_4gram = 0.9231`, `flat_penalty_stopped_on_eos = false`.
- **Observed behavior:** `_apply_repetition_penalty` computes `unique_ids = torch.unique(seen_ids)` and applies a **flat one-time binary penalty** (`vals / 1.12` for `vals > 0`, `vals * 1.12` for `vals <= 0`) regardless of how many times a token has repeated. Once a greedy 3-gram or 4-gram loop (`A B C D -> A B C D`) completes a single cycle, all tokens `{A, B, C, D}` are already in `unique_ids`, so **every token in the cycle is scaled by the exact same `1/1.12` factor**. Their relative argmax ordering is 100% unchanged, and unless `<|eos|>` or an unseen token exceeds `max(z_cycle) / 1.12`, the loop continues until `max_new_tokens=192` (`eos=False`).
- **Why it matters:** Directly explains why Stage-3 still suffered `repeat_4gram=0.7619` and `0.9206` (`eos=False`) under `T=0.0, repetition_penalty=1.12` despite fixing Stage-2's `penalty_scope="all"` bug.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Distinguish diagnostic evaluation (`repetition_penalty=1.0` greedy baseline to expose true attractors) from inference-time anti-looping (e.g., frequency-weighted penalty `alpha * count(t)` or presence/frequency penalty, or an explicit `no_repeat_ngram_size=4` cap, tested specifically on math/code to ensure equations aren't corrupted).
- **Expected impact:** Eliminates infinite greedy phrase loops at inference time while preserving honest loop telemetry during evaluation.
- **Verification test:** `benchmark/run_diagnostic_benchmark.py --mode self-test` (`verify_generation_mechanics`) already demonstrates the flat-set failure mode (`repeat_4gram=0.9231`); re-run with a frequency-weighted penalty to verify `repeat_4gram` drops to `0.0` / EOS or non-looping continuation.

---

### Finding EG-3 — `cmd_evaluate` Hardcodes Undocumented Decoding Overrides, Mixes Incompatible Prompt Suites, and Runs Unfiltered Off-Topic Retrieval
- **Severity:** **High**
- **Evidence:**
  - `scripts/run_training.py:294-337`: `qualitative_samples` merges 6 raw `STAGE1_CONTINUATION_PROMPTS` decoded with `(T=args.temperature, top_k=args.top_k, rep_penalty=args.repetition_penalty)` and 10 `SFT_QA_PROMPTS` formatted with `format_sft_prompt(p)` decoded with **hardcoded** `(T=0.0, top_k=None, rep_penalty=1.12, penalty_scope="generated")` (`lines 310-322`), without tagging suite or decoding parameters on each sample (`_run_prompt_batch`, `lines 135-146`).
  - `scripts/run_training.py:390-397`: `report["decoding"]` logs only `args.temperature`, `args.top_k`, `args.repetition_penalty`, omitting the hardcoded overrides used by `qa_greedy`, `grounded_qa_samples` (`lines 363-375`, hardcoded `1.12`), and `gsm8k_test` (`lines 170-180`, hardcoded `1.0`).
  - `scripts/run_training.py:356-362` vs. `nexus/data/sft.py:251-264`: Training applies BM25 grounding **only** to `smoltalk` (never `gsm8k`) when `min_matched_terms=3` and `hits[0].score >= 8.0`. By contrast, `cmd_evaluate` runs `retriever.query(qp, top_k=1, min_matched_terms=2)` with **no minimum score threshold** across **all 10 `SFT_QA_PROMPTS`** including math problems (`2x + 5 = 15`, `60 km/h * 2.5 h`).
  - `scripts/run_training.py:139`: `tok.decode(gen_ids, skip_special_tokens=True)` strips any non-EOS special tokens (`<|unk|>`, `<|pad|>`, `<|bos|>`) from logged `completion` strings while keeping them in `generated_token_count` and n-gram metrics.
- **Observed behavior:**
  1. `report["qualitative_samples"]` mixes two different tasks and two different decoding policies under a single misleading `report["decoding"]` header.
  2. `grounded_qa_samples` injects low-score, off-topic `Context:` passages (e.g., quadratic formula for `2x + 5 = 15`, Mars watercourses for ice floating, plant nutrition for water cycle, capacitor energy storage for RAM vs storage — `ORIGINAL_REQUEST.md:21`), testing an out-of-distribution retrieval regime never allowed by `sft.py:251-264` and conflating retriever failure with model failure.
  3. `cmd_evaluate` records zero aggregate task metrics across `SFT_QA_PROMPTS` or `grounded_qa_samples` (no correctness, relevance, coherence, instruction adherence, or aggregate `eos_completion_rate`).
- **Why it matters:** Evaluation reports misattribute BM25 retrieval noise to model grounding failure, hide CLI parameter mismatches across sub-evals, and lack structured capability pass/fail metrics beyond perplexity and `distinct_n`.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:**
  1. Separate `stage1_continuation_samples`, `qa_greedy_samples`, `qa_sampled_samples`, and `grounded_qa_samples` into explicit named report sections with per-section `decoding` metadata.
  2. Separate **Mode A (Closed-book)** from **Mode B (Relevant-Context-Assisted)** using fixed, verified reference contexts (like `STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json`) rather than unthresholded noisy BM25 hits, and evaluate BM25 retrieval quality separately with `score >= 8.0, min_matched_terms=3`.
  3. Compute and log all 7 capability metrics (correctness, relevance, coherence, `repeat_4gram`, instruction adherence, `eos_completion_rate`, exact-match accuracy) and flag non-EOS special tokens (`<|pad|>`, `<|unk|>`, `<|bos|>`) if generated.
- **Expected impact:** Eliminates confounding between retrieval noise, decoding overrides, and model capability, and makes regressions immediately quantifiable.
- **Verification test:** Run `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py --mode evaluate-checkpoint` on both Stage-1 and Stage-3 Drive checkpoints under identical decoding settings.

---

### Finding EG-4 — GSM8K Extractor Has Confirmed Edge-Case Bugs (`7/17` Passed), Though `2%` (`2/100`) Accuracy Is Primarily Genuine Model/Looping Failure
- **Severity:** **Medium**
- **Evidence:**
  - `nexus/evaluation/evaluate.py:140-150` (`extract_numeric_final_answer`) and `scripts/run_training.py:150-191` (`_evaluate_gsm8k_test`).
  - Local 17-case verification (`STAGE6A_ACCURACY_AUDIT/benchmark/benchmark_local_verification.json`): `extract_numeric_final_answer` passed **`7 / 17`**, whereas hardened canonical extraction (supporting `Decimal` normalization and `fractions.Fraction`) passed **`17 / 17`**. Specific confirmed repo failures:
    - `decimal_zero_suffix`: `"Final Answer: 150.0"` -> repo returns `"150.0"` != `"150"` (`exact_match=False` on `pred == gold` at `run_training.py:183`).
    - `plus_sign_integer`: `"Final Answer: +18"` -> repo returns `"+18"` != `"18"`.
    - `currency_space_after_dollar`: `"Final Answer: $ 150 (total 3 items)"` -> `m_final` misses `$ 150`, falls back to `nums[-1]` -> returns **`"3"`** instead of `"150"`.
    - `dollar_before_minus`: `"Final Answer: $-50 (from 100)"` -> `m_final` misses `$-50`, falls back to `nums[-1]` -> returns **`"100"`** instead of `"-50"`.
    - `bold_markdown_final`: `"Final Answer: **150** (not 10)"` -> `m_final` misses `**150**`, falls back to `nums[-1]` -> returns **`"10"`** instead of `"150"`.
    - `fraction_answer_5_over_2` & `fraction_inline_x_eq_5_over_2`: `"Final Answer: 5/2"` returns **`"5"`**, and `"2x + 5 = 15 so x = 5/2"` returns **`"2"`** (grabbing the denominator) instead of `"5/2"`.
    - `hyphen_subtraction_no_space`: `"Compute 10-5."` -> `nums` matches `["10", "-5"]` -> returns **`"-5"`** instead of `"5"`.
    - `comma_only_no_digits`: `"Yes, that is true, indeed."` -> `[\d,]+` matches `","` -> returns **`""`** (empty string) instead of `None`.
    - `leading_decimal_dot_5`: `"Half is .5"` -> returns **`"5"`** instead of `"0.5"`.
  - `_evaluate_gsm8k_test` (`run_training.py:170-191`) hardcodes `temperature=0.0, repetition_penalty=1.0`, `max_new_tokens=max(128, args.max_new_tokens)` (`192` in Colab), omits `normalize_text` on `row["question"]`, and logs **only** 4 fields (`split`, `evaluated`, `exact_match_count`, `exact_match_accuracy`) — hiding `eos_completion_rate`, `final_answer_marker_rate`, and `repeat_4gram`.
- **Observed behavior:** `extract_numeric_final_answer` misparses several real formatting variants (`.0`, `+`, `$ 150`, `**150**`, `5/2`, `10-5`, `.5`, comma-only strings), AND `_evaluate_gsm8k_test` runs unpenalized greedy (`rep_penalty=1.0`) without recording whether failures came from looping/truncation (`eos=False`) or wrong arithmetic.
- **Why it matters:** While extraction bugs **do not explain** the bulk of the `2%` (`2/100`) accuracy (since qualitative math probes like `2x + 5 = 15` fail arithmetic outright with `x = 15` and `5/2`, and the `nums[-1]` fallback is permissive when `Final Answer:` is missing), the missing diagnostics make it impossible to tell how many of the `98` failures looped at `rep_penalty=1.0` vs. output `.0`/formatted numbers vs. computed wrong values.
- **Root cause confidence:** **Confirmed** (code & 17-case probe); exact GSM8K failure-mode breakdown on `best_val.pt` is Drive-gated.
- **Recommended fix:** Upgrade `extract_numeric_final_answer` to canonicalize via `Decimal` and reduced `Fraction` (stripping `.0` / `+` / `$ ` / `**` markdown, guarding binary `-` hyphens and date chains, requiring at least one digit `\d`), normalize `row["question"]` via `normalize_text`, and log `final_answer_marker_rate`, `eos_completion_rate`, and `mean_repeat_4gram` inside `gsm8k_test` (plus sample failure traces).
- **Expected impact:** Eliminates false-negative formatting mismatches and exposes the exact split between arithmetic failure, looping, and truncation on GSM8K.
- **Verification test:** Include the 17-case matrix from `run_diagnostic_benchmark.py:verify_gsm8k_extractor_edges` as unit tests for `extract_numeric_final_answer`.

---

### Finding EG-5 — Stage-1 vs. Stage-3 Never Evaluated on an Identical Closed-Book Q&A / Math Benchmark (Only Stage-1 Retention Shows `+48.3%` Perplexity Regression)
- **Severity:** **High**
- **Evidence:**
  - `experiments/logs/nexus_20m_stem_main_report.json:50-62`: Stage-1 `best_val.pt` evaluated only on `stem_v3_main` validation shards (`val_loss=2.9604, ppl=19.3049`) and raw `QUALITATIVE_PROMPTS` at `max_new_tokens=48, T=0.6, top_k=25, rep_penalty=1.15`.
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:61-72` and `scripts/run_training.py:276-383`: Stage-3 `best_val.pt` evaluated `stage1_retention` on `stem_v3_main` (`val_loss=3.3543, ppl=28.6259` — **`+0.3940` nats / `+48.3%` perplexity degradation**), plus `sft_val` (`ppl=4.3891`), formatted `SFT_QA_PROMPTS` (`max_new_tokens=192, T=0.0, rep_penalty=1.12`), and `gsm8k_test` (`2/100`).
  - `scripts/run_training.py:337-352, 379`: When `is_sft` is `False` (Stage-1), `cmd_evaluate` skips `format_sft_prompt`, `T=0.0` greedy, `grounded_qa_samples`, and `gsm8k_test`.
- **Observed behavior:** There is **zero apples-to-apples closed-book Q&A, math, instruction-following, or GSM8K comparison** between Stage-1 (`nexus_20m_main_run/checkpoints/best_val.pt`) and Stage-3 (`nexus_20m_sft_v3_run/checkpoints/best_val.pt`). On the only shared evaluation set (`stem_v3_main` validation), Stage-3 regressed from `ppl 19.30` to `28.63`.
- **Why it matters:** Without an identical closed-book + continuation benchmark run on both checkpoints, we cannot quantify how much Q&A/instruction accuracy SFT actually gained vs. how much Stage-1 factual knowledge it forgot (`+0.3940` nats).
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Run `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py --mode evaluate-checkpoint` on **both** Stage-1 `best_val.pt` and Stage-3 `best_val.pt` under identical decoding (`T=0.0`, `max_new_tokens=192`, `rep_penalty=1.0` and `1.12`) across Mode A, Mode B, and Continuation, plus Stage-1 `gsm8k_test` baseline (`--gsm8k-max-samples 100`).
- **Expected impact:** Establishes a rigorous before/after SFT capability vs. forgetting scorecard.
- **Verification test:** Compare `stage1_benchmark.json` vs `stage3_benchmark.json` produced by `run_diagnostic_benchmark.py` on Drive.

---

### Finding EG-6 — Context-Window Slide (`idx[:, -context_length:]`) Silently Truncates Long Prompts & Shifts Learned Positional Embeddings
- **Severity:** **Medium**
- **Evidence:**
  - `nexus/evaluation/generate.py:84, 89`: `idx = torch.tensor([seed_ids[-context_length:]], ...)` and `idx_cond = idx[:, -context_length:]`.
  - `nexus/model/embeddings.py:40-43`: `positions = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)` (learned absolute embeddings `0..511`).
  - `run_diagnostic_benchmark.py` (`verify_generation_mechanics`): confirmed `context_slide_len_10_on_ctx_12 = 10` when `len(prompt_ids) + max_new_tokens = 8 + 10 = 18 > 12`.
- **Observed behavior:** Whenever `len(prompt_ids) + generated_len > 512`, `generate_tokens` silently drops the oldest tokens (the `"Context: ..."` passage and `"Question: ..."` header) and feeds the remaining suffix starting at position index `0`. For Stage-3 closed-book `SFT_QA_PROMPTS` (`~15–30` tokens + `192` generated = `< 230 << 512`), this did not fire. For `grounded_qa_samples` (`750` chars ≈ `150–200` tokens + `192` = `~390 < 512`), it stayed within `512` for single-turn prompts, **but** any longer retrieved passage or `max_new_tokens >= 320` silently erases the `Context:` and shifts all positional embeddings.
- **Why it matters:** Future increases to `max_new_tokens` (e.g., `256`–`384` for GSM8K) combined with multi-sentence retrieved context will silently drop the context/question mid-generation without any warning or telemetry flag.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Enforce `effective_max_new = min(max_new_tokens, context_length - len(prompt_ids))` during single-turn Q&A evaluation (or log `context_truncated: bool` explicitly in generation metadata).
- **Expected impact:** Prevents silent prompt loss and positional-index shift in context-assisted or long-reasoning evaluation.
- **Verification test:** Unit test verifying `context_truncated` flag or bounded `max_new_tokens` when `len(prompt_ids) + max_new_tokens > context_length`.

---

## 3. Explicit Answers to Relevant Mandatory Technical Questions (Q3, Q7, Q8, Q9, Q11)

### Q3: Is EOS being learned and generated correctly?
- **Partially learned, but unreliably generated due to decoding loops and mixed replay EOS supervision.**
- **Evidence:** In Stage-3, `SFTDataset` (`nexus/data/sft.py:429-434`) uses `drop_truncated=True`, guaranteeing `eos_token_id` is present in 100% of kept SFT targets (fixing Stage-2's silent `[:513]` EOS stripping). When Stage-3 reaches a clean coherent conclusion (e.g., grounded DNA sample, `repeat_4gram=0.0273`, `docs/EXPERIMENT_LOG.md:20`), it **does** stop on `<|eos|>`. However, on prompts that enter greedy 3–4-gram loops (`water cycle` `repeat_4gram=0.7619`, `ice floating` `0.9206` in `ORIGINAL_REQUEST.md:21`), `<|eos|>` logit never beats the flat-penalized loop tokens (`generate.py:34-43`), causing `eos=False` at `max_new_tokens=192`. Additionally, `stem_replay` (`1,200` rows, `prompt=""`, `sft.py:309-324`) still supervises `<|eos|>` at arbitrary `<=900`-char encyclopedia cutoffs rather than Q&A endings, weakening Q&A stop calibration.

### Q7: Is the evaluation pipeline reporting accurate results?
- **Mixed: validation loss/perplexity (`1.4791` / `4.3891`, `smoltalk=4.38`, `gsm8k=4.45`, `stage1_retention=28.63`) is mathematically accurate, but generative/GSM8K/grounded evaluation has significant reporting gaps and unimplemented claims.**
- **Evidence:**
  1. `evaluate_model` and `evaluate_sft_sources` (`nexus/evaluation/evaluate.py:53-137`) accurately compute token-weighted FP32 cross-entropy and separate per-source metrics with `batch_size=32`.
  2. `extract_numeric_final_answer` (`evaluate.py:140-150`) has confirmed edge-case bugs (`7/17` passed vs. `17/17` hardened; e.g., `150.0 != 150`, `$ 150` / `**150**` fallback trap, `5/2 -> 2` or `5`, `10-5 -> -5`, comma-only `""`), and `_evaluate_gsm8k_test` omits `eos_completion_rate` and `repeat_4gram` while using `rep_penalty=1.0` (different from `qa_greedy`'s `1.12`). Still, `2%` (`2/100`) primarily reflects genuine math/looping failure rather than just an extraction bug.
  3. `cmd_evaluate` mixes `STAGE1_CONTINUATION_PROMPTS` (sampled) and `SFT_QA_PROMPTS` (hardcoded greedy `1.12`) into `qualitative_samples` without per-item tags, runs unfiltered BM25 (`min_matched_terms=2`, no `score >= 8.0` threshold) on math prompts in `grounded_qa_samples`, and omits capability/correctness/instruction-adherence scoring.
  4. `docs/EXPERIMENT_LOG.md:20` inaccurately states looping was `"resolved cleanly via no_repeat_ngram_size=3"`, which does not exist in `nexus/evaluation/generate.py`.

### Q8: Are prompt formats consistent between training and inference?
- **Consistent for closed-book Q&A (`SFT_QA_PROMPTS` and `gsm8k_test`), inconsistent for grounded evaluation and Stage-1 continuation mixing.**
- **Evidence:** Both training (`sft.py:32-38, 130`) and Q&A inference (`run_training.py:169, 296`) use `format_sft_prompt(q)` = `"Question: {q}\nAnswer:"` (with `" {a}"` seam parity verified in `tests/test_sft_pipeline.py:89-101`). However:
  1. `STAGE1_CONTINUATION_PROMPTS` (`run_training.py:295`) use raw incomplete fragments (`"Photosynthesis is"`), intentionally matching Stage-1 pretraining rather than SFT Q&A.
  2. `grounded_qa_samples` (`run_training.py:359-362`) injects `Context:` on `gsm8k`-style math questions (never grounded in training) and removes training's `score >= 8.0, min_matched_terms=3` filter (`sft.py:256-257`).
  3. `stem_replay` (`1,200` rows, `prompt=""`, `sft.py:320`) trains empty-prompt continuation alongside `Question: ...\nAnswer:`.

### Q9: Is the model suffering from repetition, semantic drift, or both?
- **Both — driven by distinct mechanisms that reinforce each other.**
- **Evidence:**
  1. **Severe greedy repetition:** `water cycle` (`repeat_4gram=0.7619`, `eos=False`) and `ice floating` (`repeat_4gram=0.9206`, `eos=False`) under `T=0.0, rep_penalty=1.12` (`ORIGINAL_REQUEST.md:21`), sustained mathematically by `_apply_repetition_penalty`'s flat `torch.unique` penalty (`generate.py:40-43`).
  2. **Semantic drift & factual hallucination:** Even without looping, closed-book answers drift into false predicates (`photosynthesis` converting light into water, `2x + 5 = 15` yielding `x = 15` / `5/2`, `ORIGINAL_REQUEST.md:21`), and off-topic BM25 `Context:` strings hijack generation into unrelated domains (plant nutrition, Mars watercourses, capacitors, quadratic formula).

### Q11: Is the Stage-3 checkpoint better than Stage-1 on a genuinely identical evaluation set?
- **Unknown on closed-book Q&A/math (never compared identically), and demonstrably WORSE on the only identical set measured (`stem_v3_main` validation: `ppl 28.63` vs. `19.30`).**
- **Evidence:** Stage-1 (`nexus_20m_stem_main_report.json`) was evaluated only on `stem_v3_main` (`val_loss=2.9604, ppl=19.3049`) and raw 48-token sampled continuations (`T=0.6, top_k=25, rep_penalty=1.15`). Stage-3 (`nexus_20m_stem_sft_v3_report.json`) was evaluated on `sft_val`, formatted 192-token Q&A, `gsm8k_test`, and `stage1_retention` (`val_loss=3.3543, ppl=28.6259` — `+0.3940` nats worse than Stage-1). Because Stage-1 was never run on `SFT_QA_PROMPTS` or `gsm8k_test` and Stage-3's `STAGE1_CONTINUATION_PROMPTS` used `192` tokens / `rep_penalty=1.12` instead of `48` / `1.15`, **no identical generative comparison exists**. Running `benchmark/run_diagnostic_benchmark.py --mode evaluate-checkpoint` on both Drive checkpoints is required to answer Q11 quantitatively across all 5 domains.

---

## 4. Isolated Fixed Diagnostic Benchmark & Local Verification

### Benchmark Artifacts Created (Read-Only / Isolated, Hardened `stage6a_v2`)
1. **`STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json`** (`stage6a_v2`):
   - **27 Q&A / Instruction items** across all 5 required domains (`math`: 6, `science`: 6, `computer_science`: 5, `general_knowledge`: 5, `instruction_following`: 5), incorporating existing `SFT_QA_PROMPTS` (`10`), `NEXUS_MODEL_QUALITY_AUDIT` prompts (`3`), and canonical items (`14`), plus **6 `STAGE1_CONTINUATION_PROMPTS`**.
   - **Hardened Rubric Controls:** `relevance_terms` explicitly exclude question-echo tokens so parroting the prompt scores `relevance = 0.0`; `inst_01` enforces `min_distinct_concepts = 3` across distinct renewable sources rather than passing a single keyword.
   - **Strict Mode Separation:**
     - **Mode A (Closed-book):** `format_sft_prompt(question, context=None)` — zero retrieved context.
     - **Mode B (Context-assisted):** `format_sft_prompt(question, context=reference_context)` — clean, verified, directly relevant 1–2 sentence context ONLY (eliminating off-topic BM25 noise).
2. **`STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py`**:
   - Uses `nexus`'s actual `NexusTransformer`, `load_checkpoint`, `load_tokenizer`, `format_sft_prompt`, `generate_tokens`, `distinct_ngram_ratio`, `repeat_ngram_rate`, and `extract_numeric_final_answer`.
   - Computes all **7 required metrics** globally and per domain: `(1) correctness` (0–1 + 0–2 rubric; instruction-following correctness gated by `instruction_adherence`), `(2) relevance` (answer-side terms), `(3) surface_fluency` + bounded heuristic `coherence` (`off_topic_fluency_flag` caps `coherence <= 0.25` when `relevance == 0.0` and `concept_recall == 0.0`; heuristic proxies do not replace human rubric inspection on the 27 live outputs), `(4) repeat_4gram` (BPE-tokenized via `token_ids` or `--tokenizer-json` in `--mode score-transcripts`, else explicitly tagged `"word_fallback"`), `(5) instruction_adherence` (requiring `Final Answer:` / `####` on math without bare `=`), `(6) eos_completion_rate`, and `(7) exact_match_accuracy` (strictly separating the 5 math numeric items `exact_match_count=5` from the 3 `instruction_following` exact-value items `instruction_exact_count=3` gated by `instruction_adherence == 1.0`).
   - Supports `--mode evaluate-checkpoint` (ready for Drive Stage-1 and Stage-3 `.pt` checkpoints), `--mode score-transcripts` (with optional `--tokenizer-json`), and `--mode self-test`.
3. **`STAGE6A_ACCURACY_AUDIT/benchmark/benchmark_local_verification.json`** (executed locally via `.venv\Scripts\python.exe`):
   - **GSM8K Extractor Matrix:** Repo `extract_numeric_final_answer` passed `7/17`; hardened canonical extractor passed `17/17` (including `"Final Answer: 5/2"` -> `"5/2"` and `"2x + 5 = 15 so x = 5/2"` -> `"5/2"`).
   - **Generation Mechanics Probe:** Verified flat-set `rep_penalty=1.12` greedy loop persistence (`repeat_4gram=0.9231`, `eos=False`), EOS stopping (`[3]`), `penalty_scope="generated"` vs `"all"`, and context-window slide (`len=10` on `ctx=12`).
   - **End-to-End Fixture, Calibration & 5 Adversarial Scorer Probes (`scorer_adversarial_checks.passed == true`):**
     - `adv_inst01_one_word` (`"Solar"`): `correctness=0.0`, `instruction_adherence=0.0` (does not pass 3-source requirement).
     - `adv_math01_bare_equals_fraction` (`"2x + 5 = 15 so x = 5/2"`, `eos=False`): `hardened_extracted="5/2"`, `instruction_adherence=0.5` (bare `=` rejected), `exact_match_hardened=False`.
     - `adv_sci02_question_echo` (`"Ice floats on liquid water."`): `relevance=0.0`, `correctness=0.0`, `off_topic_fluency_flag=True`, `coherence=0.25`.
     - `adv_gk01_word_salad` (`"The purple elephant dances rapidly under twelve blue chairs."`): `surface_fluency=1.0`, `relevance=0.0`, `off_topic_fluency_flag=True`, `coherence=0.25`.
     - `adv_inst05_word_limit_violation` (21-word response ending in `100`): `instruction_adherence=0.0`, `correctness=0.0`, `exact_match_applicable=False`, `instruction_value_match=False`.

### Exact Colab / Drive Commands to Score Stage-1 vs. Stage-3 Checkpoints
```bash
# Stage-1 Base Checkpoint (identical suite + decoding)
python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --temperature 0.0 --repetition-penalty 1.0 --max-new-tokens 192 \
  --out STAGE6A_ACCURACY_AUDIT/benchmark/stage1_greedy_raw.json

# Stage-3 SFT Checkpoint (identical suite + decoding)
python STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py \
  --mode evaluate-checkpoint \
  --checkpoint /content/drive/MyDrive/nexus-llm-runs/nexus_20m_sft_v3_run/checkpoints/best_val.pt \
  --model-config configs/model_nexus_20m.yaml \
  --tokenizer-json /content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json \
  --temperature 0.0 --repetition-penalty 1.0 --max-new-tokens 192 \
  --out STAGE6A_ACCURACY_AUDIT/benchmark/stage3_greedy_raw.json
```
