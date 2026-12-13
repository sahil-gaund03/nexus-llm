# Milestone 6A — Independent Technical Review (`INDEPENDENT_REVIEW.md`)

**Role:** Agent 5 — Independent Technical Reviewer (Milestone 6A: Accuracy Recovery & Stage-3 Diagnostic Audit)  
**Target System:** `nexus-20m` (`17,465,088` parameters; `14,195,712` core block params; Stage-3 run `nexus-20m-stem-sft-v3`)  
**Scope & Strict Read-Only Attestation:** Independent adversarial review of `ORIGINAL_REQUEST.md`, all seven audit/synthesis documents in `STAGE6A_ACCURACY_AUDIT/`, the isolated benchmark artifacts (`diagnostic_benchmark.json`, `run_diagnostic_benchmark.py`, `benchmark_local_verification.json`), and primary repository source files, configs, and JSON logs. Zero existing repository files, configs, datasets, tokenizers, or checkpoints were modified, and zero training, ONNX export, or React builds were initiated.

---

## 1. Independent Verification Ledger (Agents 1–4 & Synthesis)

Every numerical claim, line citation, formula, and probe result below was independently checked directly against repository files and read-only `.venv\Scripts\python.exe` probes.

| # | Audited Claim & Source Report(s) | Primary Evidence Checked | Status | Reviewer Verification Note |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `nexus-20m` = `17,465,088` total params; `14,195,712` core blocks; `~3.27M` embeddings (Agents 1–4, Synthesis) | `configs/model_nexus_20m.yaml`; `nexus/model/transformer.py:49-119`; `.venv` probe | **Confirmed** | Measured: `blocks=14,195,712`, `ln_final=768`, `tok_emb=3,072,000`, `pos_emb=196,608` (`emb_sum=3,268,608`), `total=17,465,088`. (`TRAINING_PIPELINE_AUDIT.md:52` omits `pos_emb`, writing `3.07M-embedding`.) |
| 2 | `smoltalk` = `82.58%` of val tokens (`228.74` tok/ex vs `86.12` `gsm8k`, `2.66x`) (Agents 1, 2, Synthesis) | `experiments/logs/nexus_20m_stem_sft_v3_report.json:45-59` | **Confirmed** | `140,904 / 170,617 = 82.5850%`; `140,904 / 616 = 228.7403`; `29,713 / 345 = 86.1246`; `228.7403 / 86.1246 = 2.6559x`. |
| 3 | `smoltalk` supplies `~77.1%` (Agent 1) or `~76.7%` (Agent 2) of train supervised tokens | `nexus/data/sft.py:299-328`; `nexus_20m_stem_sft_v3_report.json:20-22` | **Partially Confirmed** | Both extrapolate val means (`228.74`, `86.12`) to train (`11,384`, `6,538`) while assuming unmeasured `stem_replay` mean length (`~175` tok -> `77.11%`; `~190` tok -> `76.70%`; `<=900` chars can vary `~120–240` tok). Exact train token share is Drive-gated. |
| 4 | `~3.35` epochs (`2,000` steps) & `~5,681` active tokens/step (`11.36M` active tokens) (Agent 2, Synthesis) | `scripts/run_training.py:213-217`; `configs/training_20m_sft_v3.yaml:6-8` | **Partially Confirmed** | `2000 / (19122 // 32) = 2000 / 597 = 3.3501` epochs (**Confirmed**). However, `5,681` uses **val** mean (`177.5411 * 32 = 5,681.3`), ignoring `1,200` `stem_replay` train rows (`5,607–5,757` across `150–225` replay tok/ex; Agent 2's `76.7%` implies `5,686.9`). |
| 5 | `65.32%` masked compute (`34.68%` active; `49,178.4` vs `~17,055` active tok/s, `2.88x`) (Agent 2) | `nexus_20m_stem_sft_v3_report.json:16, 40-42`; `nexus/training/train.py:179, 232` | **Partially Confirmed** | `170,617 / (961 * 512) = 34.6760%` active (`65.3240%` masked, `2.8838x`) is exact for **val**; applying it to train throughput (`49,178.4`) assumes train and val have identical active density despite train's `stem_replay` (`prompt=""`). |
| 6 | `<|eos|>` is `~0.56%` of supervised tokens (Agent 2, Synthesis) | `nexus/data/sft.py:429`; `nexus_20m_stem_sft_v3_report.json:40-42` | **Partially Confirmed** | `1 / 177.5411 = 0.5633%` holds for `sft_val` (zero `stem_replay`); train is ~`0.55–0.57%`. Also, low density is a mathematical consequence of `~178`-token answers, not a standalone bug. |
| 7 | `stage1_retention` degraded `ppl 19.30 -> 28.63` (`+48.3%`, `+0.3940` nats) (Agents 1, 2, 4, Synthesis) | `nexus_20m_stem_main_report.json:58-60`; `nexus_20m_stem_sft_v3_report.json:61-65` | **Confirmed** | `(28.6259025 - 19.3048760) / 19.3048760 = +48.2833%`; delta `3.354312 - 2.960358 = +0.393954` nats (Agent 1 rounds to `+0.3939` from 4-dp values). |
| 8 | Stage-3 LR schedule (`1.2e-4 -> 1.2e-5`), AdamW opt groups `[34, 66]`, masking `-100`, seam invariance, `0.0` pad leakage (Agent 2) | `scheduler.py:9-49`; `optimizer.py:22-39`; `sft.py:32-37, 447-454`; `attention.py:32-60`; `.venv` probe | **Confirmed** | `.venv` verified `Opt groups: [34, 66] [17424384, 40704]` and `lr_multiplier` `[0.01, 1.0, 1.0, 0.587161, 0.100001, 0.1]`. |
| 9 | `clean_gsm8k_answer` deletes solitary `<<10+5=15>>` tags (Agent 1, Synthesis) | `nexus/data/sft.py:21-22, 40-44`; `.venv` probe | **Confirmed** | `.venv` confirmed `'Total is 15 apples.\n\nFinal Answer: 15'`, though exact prevalence in GSM8K is unmeasured. |
| 10 | `decontaminated=0` misses `gsm8k_test`, Stage-1 `val`, and `6/6` paraphrases; inverted docstring (Agent 1, Synthesis) | `scripts/prepare_sft.py:49`; `nexus/data/sft.py:61-82, 245-247`; `.venv` probe | **Confirmed** | `.venv` verified all 6 paraphrases returned `False` while `"What is the water cycle?"` returned `True` via `STAGE1_CONTINUATION_PROMPTS`. |
| 11 | `stem_replay` (`1,200`) reads sequentially from `openstax` head (`0%` other 3 sources); `snap_to_sentence_limit` collapses `\n\n` (Agent 1, 3) | `nexus/data/sft.py:299-312`; `nexus/data/source.py:267-272`; `nexus/retrieval.py:57-68` | **Confirmed** | `stream_sources_sequentially` writes `10,000` `openstax` first (~`9,500` in train); `.venv` verified `'Title: Cell Biology\n\nCells...' -> 'Title: Cell Biology Cells...'`. |
| 12 | `BM25` truncates to `15k` (train) / `25k` (eval) (`0% fineweb-edu`), indexes `[:2]` paras, drops `len <= 1`, `eval` uses `min_score=0.0` (Agent 3) | `nexus/retrieval.py:11-55, 118-179`; `sft.py:193, 256`; `scripts/run_training.py:357-362` | **Confirmed** | `.venv` verified `_tokenize_terms` outputs for all 6 prompts (`x`, `5`, `2.5` dropped; `difference`, `between`, `solve`, `weeks` kept). |
| 13 | "At least 4–5 of the 10 grounded prompts failed... including **plant growth regression** for dark closet" (Agent 3, `ROOT_CAUSE_ANALYSIS.md:30`) | `ORIGINAL_REQUEST.md:21`; `docs/EXPERIMENT_LOG.md:20`; `RETRIEVAL_CONTEXT_AUDIT.md:12, 78` | **Challenged** | Only **4** grounded failures are in `ORIGINAL_REQUEST.md:21` and `EXPERIMENT_LOG.md:20` (`water cycle`, `ice float`, `RAM vs storage`, `2x+5=15`). The 5th (*plant regression*) came from Agent 3's tiny local fixture probe, NOT Stage-3 logs. |
| 14 | Local BM25 collision scores (`score=5.41..8.91`) cited in Synthesis (`ROOT_CAUSE_ANALYSIS.md:103, 169`) | `RETRIEVAL_CONTEXT_AUDIT.md:68-80` | **Partially Confirmed** | Agent 3 noted these came from a tiny ~45-doc local fixture; Synthesis omitted that caveat. BM25 IDF/scores on Drive's 25k corpus will differ. |
| 15 | `docs/EXPERIMENT_LOG.md:20` claims `no_repeat_ngram_size=3` resolved looping, yet `0` occurrences exist in repo (Agent 4, Synthesis) | `docs/EXPERIMENT_LOG.md:20`; `nexus/evaluation/generate.py:47-121` | **Confirmed** | Zero occurrences of `no_repeat` in `nexus/` or `scripts/`. Flat `torch.unique` `rep_penalty=1.12` cannot break formed greedy loops (`repeat_4gram=0.9231`). |
| 16 | `extract_numeric_final_answer` fails `9/16` cases (`7/16` vs `15/16` hardened) (Agent 4, Synthesis) | `nexus/evaluation/evaluate.py:140-150`; `benchmark_local_verification.json:6-156` | **Confirmed** | Confirmed `7/16` vs `15/16`; notably, **both** extractors fail `5/2` (`fraction_answer_5_over_2` -> `"5"`, or `"2"` in `x = 5/2`). |
| 17 | `benchmark_local_verification.json` proves scorer discrimination (`run_diagnostic_benchmark.py`) (Agent 4, Synthesis) | `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py`; `.venv` probe | **Challenged** | Code executes E2E, but `.venv` adversarial probes reveal 5 scorer flaws (`=` falsely passes math `instruction_adherence`, `inst_01` passes 1-word `"Solar"`, `relevance` rewards question-echoing, `coherence` scores word salad `1.0`, word-vs-BPE `repeat_4gram` mismatch). |
| 18 | `Exp-1` isolates `"strictly ONE major variable"` (`edu-sft-v4-ungrounded`) (`RECOMMENDED_IMPROVEMENT_PLAN.md:27, 43-56`) | `RECOMMENDED_IMPROVEMENT_PLAN.md:43-56, 113`; `scripts/prepare_sft.py:22`; `nexus/data/sft.py:429` | **Challenged** | `Exp-1` bundles 5+ distinct interventions (removing `1,997` grounded pairs, `smoltalk` curation/length/shuffle/weight overhaul, `3k–5k` synthetic algebra drills + `<<calc>>`, `stem_replay` multi-source + `<|eos|>` removal conflicting with §3 line 113, and decontamination/dedup). |

---

## 2. Challenges to Unsupported, Over-Extrapolated, or Contradictory Claims

### Challenge 1 — Unverified 5th Grounded Failure (*Plant Growth Regression*) & Local BM25 Score Extrapolation
- **Finding:** `RETRIEVAL_CONTEXT_AUDIT.md:12` and `ROOT_CAUSE_ANALYSIS.md:30` list five Stage-3 grounded failures—including *"regression on plant growth for 'Why does a plant die if placed in a dark closet for weeks?'"*—and cite `ORIGINAL_REQUEST.md:21` and `docs/EXPERIMENT_LOG.md:20`, while Synthesis cites `score=5.41..8.91` without noting they came from a tiny synthetic local probe.
- **Severity:** **Medium**
- **Evidence:**
  - `ORIGINAL_REQUEST.md:21` lists exactly **four** grounded collisions: plant nutrition (`water cycle`), Mars watercourses (`ice floating`), capacitor energy storage (`RAM vs storage`), and quadratic formula (`2x + 5 = 15`).
  - `docs/EXPERIMENT_LOG.md:20` states explicitly: `"picked off-topic Context: on 4/10 questions"`.
  - `RETRIEVAL_CONTEXT_AUDIT.md:68-80` obtained `score=5.41..8.91` on a tiny synthetic ~45-doc local fixture (`line 71`), where BM25 IDF weights differ from the `15,000`/`25,000`-doc Stage-1 `train.jsonl` on Google Drive.
- **Observed behavior:** A hypothesis constructed by Agent 3 in a small local fixture probe was promoted into an observed Stage-3 symptom in `ROOT_CAUSE_ANALYSIS.md:30`, and local-fixture BM25 scores were cited in `ROOT_CAUSE_ANALYSIS.md:103, 169` and `EXECUTIVE_SUMMARY.md:18` as if measured on the Stage-1 corpus.
- **Why it matters:** Auditing integrity requires strict separation between observed Colab log facts (`4/10` collisions) and local synthetic-fixture hypotheses (`plant growth regression`, `score=5.41..8.91`). Furthermore, `4/10` collisions in `cmd_evaluate` (`min_matched_terms=2, min_score=0.0, max_docs=25_000`, applied even to math) does **not** prove an identical off-topic rate inside the `1,997` `sft_train.jsonl` grounded rows (`min_matched_terms=3, score >= 8.0, max_docs=15_000`, `smoltalk`-only).
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Remove `"plant growth regression"` from `Observed Symptoms` in `ROOT_CAUSE_ANALYSIS.md:30` and `RETRIEVAL_CONTEXT_AUDIT.md:12` (reclassify as a local-probe vulnerability pending `Exp-0` inspection of Drive `eval_report.json`), qualify `score=5.41..8.91` as `"tiny local fixture scores"`, and measure the actual off-topic rate of `1,997` Drive training rows in `Exp-0`.
- **Expected impact:** Restores strict epistemic boundary between Drive-logged symptoms and local unit-level reproduction.
- **Verification test:** Inspect `grounded_qa_samples` in Drive `nexus_20m_sft_v3_run/eval_report.json` and run an answer-overlap audit on the `1,997` grounded rows in Drive `sft_train.jsonl` during `Exp-0`.

---

### Challenge 2 — Cross-Agent & Internal Contradictions (`stem_replay` `<|eos|>`, SmolTalk Cap, Abstention Share, `smoltalk` Stream Citation)
- **Finding:** Multiple reports contradict each other—and `RECOMMENDED_IMPROVEMENT_PLAN.md` contradicts itself—on `stem_replay` `<|eos|>` handling, target `smoltalk` token ceilings, abstention percentages, and Stage-2 vs Stage-3 stream shuffling evidence.
- **Severity:** **High**
- **Evidence:**
  - **`stem_replay` `<|eos|>` vs `SFTDataset` invariant:** `RECOMMENDED_IMPROVEMENT_PLAN.md:51` (`Exp-1`) specifies `stem_replay` `"without arbitrary mid-article <|eos|> cutoffs"`, and `ROOT_CAUSE_ANALYSIS.md:129` says `"Remove <|eos|> termination from stem_replay truncated snippets"`. Yet `RECOMMENDED_IMPROVEMENT_PLAN.md:113` ("What Should NOT Be Changed") mandates preserving `SFTDataset` `<= 513 span preserving <|eos|>`, while `nexus/data/sft.py:429` unconditionally appends `[eos_token_id]` to every row (`tests/test_sft_pipeline.py:84-86` asserts `tgt_rep` ends with `eos_id=1`).
  - **Target `smoltalk` token share:** `DATASET_QUALITY_AUDIT.md:84` specifies `<= 55%`; `DATASET_QUALITY_AUDIT.md:259` & `ROOT_CAUSE_ANALYSIS.md:96` specify `<= 50%`; `RECOMMENDED_IMPROVEMENT_PLAN.md:16, 49` specifies `<= 45%`. Similarly, train token share estimates differ slightly (`77.1%` Agent 1 vs `76.7%` Agent 2) because both assume unmeasured `stem_replay` lengths (`~175` vs `~190` tok/ex), and Agent 2's `~5,681` active tok/step uses the **val** mean (`177.54 * 32`, excluding `stem_replay`).
  - **Abstention share in `Exp-3`:** `RECOMMENDED_IMPROVEMENT_PLAN.md:18` states `10–15%` negative-context abstention pairs (matching Agent 1 `line 60`), while `line 73` (`Exp-3` details) states `~3% of train` (and Agent 3 `line 145` states `~5–10%`).
  - **`Exp-2` replay share:** `RECOMMENDED_IMPROVEMENT_PLAN.md:17` lists raising `stem_replay` to `~15–20%`, while `line 62` warns to keep the `Exp-1` dataset fixed first.
  - **Stage-2 vs Stage-3 `smoltalk` evidence conflation:** `DATASET_QUALITY_AUDIT.md:73` cites Stage-2 `DATASET_QUALITY_REPORT.md:118` Sample docs 0–2 (`shuffle_buffer_size=0`) without noting Stage-3 changed `shuffle_buffer_size=500` (`sft.py:215`), and describes `300,000` as the scan span whereas `kept >= 12,000` breaks far earlier (`~25k–45k` raw rows).
- **Observed behavior:** Implementation engineers following the synthesis documents face conflicting numeric targets (`45%` vs `50%` vs `55%`; `3%` vs `10–15%`) and an impossible instruction to drop `<|eos|>` from `stem_replay` without altering `SFTDataset` and breaking `test_sft_pipeline.py`.
- **Why it matters:** Contradictory specifications cause silent drift between code changes and experiment plans and mask whether `SFTDataset` code invariants are actually frozen.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Reconcile one canonical numeric target table across `ROOT_CAUSE_ANALYSIS.md` and `RECOMMENDED_IMPROVEMENT_PLAN.md`; clarify that `stem_replay` either keeps `<|eos|>` only on complete multi-paragraph/full-section documents (not mid-article `900`-char slices) or explicitly requires an `append_eos: bool` schema update to `SFTDataset` (and test update); and qualify `~76.7–77.1%` / `~5,681` tok/step as val-extrapolated estimates pending `Exp-0`.
- **Expected impact:** Eliminates ambiguity before Milestone 6B implementation.
- **Verification test:** Diff the reconciled target numbers across all Milestone 6A docs and confirm `Exp-0` outputs exact `sft_train.jsonl` per-source token totals.

---

### Challenge 3 — Drive-Gated Prevalence Extrapolations (`data-analysis`, `<<calc>>`, Filler, `98` GSM8K Misses)
- **Finding:** Several recommendations treat Drive-gated failure rates as `Very High` certainty (`RECOMMENDED_IMPROVEMENT_PLAN.md:16`) even though actual row-level prevalence inside the `19,122` `sft_train.jsonl` examples has never been measured.
- **Severity:** **Medium**
- **Evidence:**
  - Locally absent Drive files: `sft_train.jsonl`, `sft_val.jsonl`, `stem_v3_sft_v3_manifest.json`, `nexus_20m_main_run/checkpoints/best_val.pt`, `nexus_20m_sft_v3_run/checkpoints/best_val.pt`.
  - Unmeasured quantities assumed impactful: fraction of `12,000` `smoltalk` rows in `data-analysis`, with multi-word filler, trailing `?`, or stripped code blocks; fraction of `6,883` `gsm8k` rows with solitary `<<expr=val>>` tags; exact breakdown of `590` dropped GSM8K rows (`overlong_skipped=38` total across all sources proves most of the `590` were dropped by char bounds `>1150` or `<20` or dedup, NOT `>513` tokens); and exact failure split of `98` missed `gsm8k_test` problems.
- **Observed behavior:** Code defects (`_strip_filler_prefix`, `_CALC_TAG_RE`, `min_score=0.0`) are proven to exist in code, and `82.58%` `smoltalk` val token share is proven in JSON logs—but the *magnitude* of several sub-issues inside the built dataset is inferred rather than measured.
- **Why it matters:** Without `Exp-0`'s Drive audit, we could spend effort fixing low-frequency edge cases (e.g., if solitary `<<...>>` occurs in `<2%` of GSM8K rows or `data-analysis` is `<5%` of `smoltalk`) while missing the dominant empirical driver.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Enforce `Exp-0` read-only Drive JSONL probing (`counts` by `smoltalk` category, filler/code/`?` rates, `train_tokens_by_source`, grounded answer-context overlap, solitary `<<...>>` count, and GSM8K `eval_report` failure breakdown) **before** finalizing `Exp-1` dataset filtering rules.
- **Expected impact:** Grounds `Exp-1` changes in exact empirical frequencies from `edu-sft-v3`.
- **Verification test:** Require `Exp-0` output JSON containing all Drive-gated counts before unlocking `Exp-1`.

---

## 3. Symptom vs. Root Cause & Metric Interpretation Audit

### Challenge 4 — Over-Attribution of Closed-Book Factual Errors to `stage1_retention` Perplexity Drift Without a Stage-1 Q&A Baseline
- **Finding:** Agents 1, 2, and `ROOT_CAUSE_ANALYSIS.md` treat `stage1_retention` degradation (`ppl 19.30 -> 28.63`, `+48.3%`) as direct proof that Stage-3 erased Stage-1 factual knowledge, causing closed-book science hallucinations (`photosynthesis converts ... into water`), even though Stage-1 `best_val.pt` was never evaluated on Q&A and `28.63` PPL can reflect domain/register shift as much as factual erasure.
- **Severity:** **High**
- **Evidence:**
  - `experiments/logs/nexus_20m_stem_main_report.json:50-62`: Stage-1 `best_val.pt` has zero logged `SFT_QA_PROMPTS` or `gsm8k_test` accuracy scores.
  - `nexus_20m_stem_sft_v3_report.json:61-65`: `stage1_retention` measures token-level cross-entropy over `2,750,464` tokens of continuous Stage-1 prose shards (`openstax`/`khanacademy`/`auto_math_text`/`fineweb-edu`).
  - `NEXUS_MODEL_QUALITY_AUDIT.md:83-88`: Even before SFT, small base models struggle with factual recall at `5M` (`π/2` gravity), and `20M`'s Stage-1 closed-book factual ceiling under `Question: ...\nAnswer:` is completely unmeasured (`EVALUATION_GENERATION_AUDIT.md:104`).
- **Observed behavior:** After `2,000` steps of Q&A SFT, Stage-1 prose perplexity rises from `19.30` to `28.63`. Reports conflate this NLL shift on continuous textbook shards with proven erasure of specific Q&A facts (like photosynthesis), when part of the `+0.394` nats reflects adapting from narrative continuation to `Question:/Answer:` syntax, and part of Stage-3's science error may reflect a Stage-1 capacity/pretraining ceiling that was never high to begin with.
- **Why it matters:** If Stage-1 `best_val.pt` *already* scores poorly on Mode A science/CS in `Exp-0`, then simply lowering SFT LR (`Exp-2`, `lr=4e-5`) and gating `stage1_retention <= 22.0` will **not** magically restore factual accuracy—it could only preserve a weak baseline while underfitting SFT!
- **Root cause confidence:** **Likely** (resolved conclusively only by running `Exp-0` on Stage-1 vs Stage-3 `best_val.pt`).
- **Recommended fix:** Reframe `stage1_retention` (`ppl 19.30 -> 28.63`) as **Confirmed Distribution/Representation Drift** (and Likely Forgetting), and use `Exp-0` (`stage1_greedy_raw.json` vs `stage3_greedy_raw.json` on Mode A + Continuation) to test whether Stage-1 actually possessed the closed-book STEM facts before SFT.
- **Expected impact:** Prevents `Exp-2` from over-relying on Stage-1 retention anchoring if Stage-1 itself requires clean SFT factual supervision or retrieval.
- **Verification test:** Compare Stage-1 vs Stage-3 `correctness` on `diagnostic_benchmark.json` Mode A & Continuation in `Exp-0`.

---

### Challenge 5 — Conflating Loop *Sustenance* (`rep_penalty=1.12`) with Loop *Initiation* & Misinterpreting `<|eos|>` Token Frequency (`0.56%`)
- **Finding:** Reports accurately prove that flat `torch.unique` `repetition_penalty=1.12` cannot *break* an already-formed greedy loop, and note `<|eos|>` is `0.56%` of supervised tokens, but partially conflate loop *sustenance* with why the model enters loops at `rep_penalty=1.0`, and frame `0.56%` `<|eos|>` density as inherently sparse.
- **Severity:** **Medium**
- **Evidence:**
  - `nexus/evaluation/generate.py:34-43`: `_apply_repetition_penalty` leaves relative argmax order unchanged once cycle tokens are in `seen_ids`—which explains why `1.12` fails to *escape* a cycle, not why the model's unpenalized (`1.0`) distribution collapses into a cycle in the first place.
  - `scripts/run_training.py:175`: `gsm8k_test` runs with `repetition_penalty=1.0`, yet `2/100` failed without any `1.12` interference (exact loop vs wrong-math rate on `gsm8k_test` is Drive-gated).
  - `nexus/data/sft.py:429`: Every sequence of average supervised length `177.5` tokens mathematically has `1 / 177.5 = 0.56%` `<|eos|>` tokens; well-calibrated LMs learn `<|eos|>` from sequence-completion state, not raw unigram prior `0.56%` vs `1%`.
- **Observed behavior:** `EOS` stopping failure (`eos=False`) and `repeat_4gram` (`0.76–0.92`) are treated partly as `<|eos|>` token-frequency under-weighting (`0.56%`), prompting suggestions like `2x–5x` `<|eos|>` loss up-weighting (`TRAINING_PIPELINE_AUDIT.md:113`).
- **Why it matters:** Up-weighting `<|eos|>` loss (`2x–5x`) biases logits toward premature stopping before answers finish, while adding `no_repeat_ngram_size` without checking `rep_penalty=1.0` in `Exp-0` masks model-level entropy collapse. Also, `gsm8k val_loss = 1.4934` (`ppl = 4.45`) is not mysteriously low relative to `2%` EM: `4.45` perplexity per token compounded over multi-step numeric derivations naturally predicts near-zero exact match.
- **Root cause confidence:** **Confirmed** (code/math verified; `rep_penalty=1.0` Q&A loop rate on Drive `best_val.pt` is Drive-gated).
- **Recommended fix:** Keep `<|eos|>` loss weight at `1.0x` (do not up-weight `2x–5x`); focus on shorter, non-rambling target answers + removing `stem_replay` arbitrary `900`-char stops; and run `Exp-0` at `rep_penalty=1.0` to measure true unpenalized loop initiation vs `1.12`.
- **Expected impact:** Avoids premature-EOS truncation bugs while cleanly separating loop initiation from loop sustenance.
- **Verification test:** Compare `Exp-0` `stage3_greedy_raw.json` (`rep_penalty=1.0`) vs `stage3_greedy_rp112.json` (`rep_penalty=1.12`) on `eos_completion_rate` and `repeat_4gram`.

---

### Challenge 6 — Confirmed Heuristic Flaws & Construct-Validity Bugs in `diagnostic_benchmark.json` and `run_diagnostic_benchmark.py`
- **Finding:** Independent audit and `.venv` adversarial probes of `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py` and `diagnostic_benchmark.json` reveal **six concrete scoring and extractor flaws** that create false positives, false negatives, and cross-mode metric incompatibility.
- **Severity:** **High**
- **Evidence (all verified via read-only `.venv` probe `task-69` and source inspection):**
  1. **Math `instruction_adherence` false positive (`run_diagnostic_benchmark.py:109`):** `re.search(r"(?:final answer|####|=)", stripped, re.I)` matches any `=` sign. Probe on `"2x + 5 = 15 so x = 5/2"` (`stopped_on_eos=False`) returned **`instruction_adherence = 1.0`** (`has_final_marker: true`)—actually reproduced in `benchmark_local_verification.json:418-422`!
  2. **`inst_01` trivial `correctness = 1.0` (`diagnostic_benchmark.json:362-364`):** `key_concepts` has only one group `["solar|wind|hydro|geothermal|biomass|tidal"]`. Probe on 1-word `"Solar"` returned **`correctness = 1.0` (`rubric_0_2 = 2`)** despite listing only 1 item with zero bullets!
  3. **`relevance` question-echo gaming (`run_diagnostic_benchmark.py:240-245`):** `relevance_terms` includes words directly from the question (`ice`, `water`, `float`, `plant`, `dark`), capped at `min(3, len(rel_terms))`. Probe on `"Ice floats on liquid water."` returned `relevance = 0.6667` (and parroting `"Why does ice float on liquid water?"` hits `1.0`).
  4. **`coherence` accepts word salad (`run_diagnostic_benchmark.py:256-259`):** Computes `ascii_ratio - loop_penalty - trunc_penalty`. Probe on `"The purple elephant dances rapidly under twelve blue chairs."` (for `gk_01`) returned **`coherence = 1.0`**.
  5. **`extract_numeric_hardened` fails fractions (`5/2`) & `nums[-1]` grabs denominators (`run_diagnostic_benchmark.py:66-84`; `benchmark_local_verification.json:84-90, 428`):** Passed `15/16` (NOT `16/16`), failing `"Final Answer: 5/2"` -> `"5"` and extracting `"2"` from `"x = 5/2"`. Also in `inst_05` (`diagnostic_benchmark.json:436-445`), a 22-word response violating `max_words: 20` and ending with `"100"` scores **`correctness = 1.0`** and **`exact_match_hardened = True`** (mixing instruction items into `exact_match_count = 8`).
  6. **Incompatible `repeat_4gram` tokenization (`run_diagnostic_benchmark.py:176-180`):** `evaluate-checkpoint` computes `repeat_4gram` on BPE subword `token_ids`, whereas `score-transcripts` without `token_ids` computes it on whitespace words—making their `repeat_4gram` and `loop_detected` thresholds non-comparable.
- **Observed behavior:** The benchmark harness runs cleanly end-to-end on a toy untrained fixture (`fixture_e2e_summary`), creating confidence that the 7 metrics are calibrated, while adversarial/partial-failure completions bypass `instruction_adherence`, `correctness`, `relevance`, and `coherence` checks.
- **Why it matters:** If `Exp-0` through `Exp-5` use this benchmark to accept/reject checkpoints (`RECOMMENDED_IMPROVEMENT_PLAN.md:155-160`), models that parrot question keywords, echo `"2x + 5 = 15 = ..."`, emit 1-word answers on `inst_01`, or produce fluent off-topic ASCII prose will receive inflated `instruction_adherence`, `relevance`, `coherence`, and `correctness` scores.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Before accepting checkpoint gates in `Exp-1+`: (1) require `Final Answer:` or `####` (remove bare `=` from line `109`) for math `instruction_adherence`; (2) require `>= 3` distinct energy sources and `instruction_adherence == 1.0` (or separate `exact_match` strictly to math/JSON) on `inst_01`/`inst_05`; (3) exclude prompt-echo terms from `relevance_terms` or require non-prompt answer terms; (4) rename `coherence` to `surface_fluency` (or add sentence/punctuation/non-gibberish checks) and add human-verified rubric grading on the 27 outputs; (5) support reduced fractions (`5/2`) in `extract_numeric_hardened`; and (6) pass the Stage-1 `tokenizer.json` in `score-transcripts` when computing `repeat_4gram`.
- **Expected impact:** Prevents metric gaming and guarantees `run_diagnostic_benchmark.py` measures genuine accuracy recovery.
- **Verification test:** Add the 5 adversarial probes from `task-69` (`"Solar"`, `"2x + 5 = 15 so x = 5/2"`, `"Ice floats on liquid water."`, word-salad `gk_01`, 22-word `inst_05`) to `verify_scorer_adversarial` in `run_diagnostic_benchmark.py --mode self-test` and assert expected low scores.

---

## 4. Risk Assessment of Proposed Recommendations

### Challenge 7 — Risks of Dataset Starvation, Synthetic Overfitting, Underfitting, and Over-Abstention
- **Finding:** Several proposed fixes in `DATASET_QUALITY_AUDIT.md`, `TRAINING_PIPELINE_AUDIT.md`, `RETRIEVAL_CONTEXT_AUDIT.md`, and `RECOMMENDED_IMPROVEMENT_PLAN.md` carry tangible risks of degrading `nexus-20m`'s existing capabilities or introducing new failure modes if applied aggressively or without isolation.
- **Severity:** **High**
- **Evidence & Risk Breakdown:**
  1. **Over-aggressive decontamination (`DATASET_QUALITY_AUDIT.md:147-149`):** Filtering `response` and `stem_replay` by stopword-filtered Jaccard `>= 0.50` or 4-gram overlap against `QUALITATIVE_PROMPTS` + `STAGE1_CONTINUATION_PROMPTS` + `gsm8k_test` risks purging legitimate STEM curriculum documents covering `"photosynthesis"`, `"water cycle"`, `"binary search"`, `"RAM vs storage"`, and `"gravity"` (note `"the water cycle"` already blocked `"What is the water cycle?"` in `task-58`!).
  2. **Over-pruning `smoltalk` & dropping `data-analysis`/code (`RECOMMENDED_IMPROVEMENT_PLAN.md:49`):** Simultaneously excluding `data-analysis`, excluding multi-line code dumps, capping responses at `<=600–750` chars, and capping `smoltalk` at `<=45%` train tokens could strip CS algorithm/coding coverage and truncate nuanced multi-sentence explanations.
  3. **`3,000–5,000` synthetic arithmetic/algebra drills (`Exp-1`) at `lr=1.2e-4` for `3.35` epochs:** Injecting thousands of rigid synthetic templates (`ax + b = c`, GCD, percentages) under Stage-3's high LR (`1.2e-4`) risks (a) template memorization / benchmark leakage if templates mirror `math_01..math_06`, (b) forcing `Final Answer:` formatting onto non-math prompts, and (c) accelerating Stage-1 factual forgetting (`>28.63` PPL).
  4. **Lower LR (`4e-5`) + `1.5` epochs (`~500–600` steps) + `ppl <= 22.0` gate (`Exp-2`):** Stage-3 `sft_val` improved monotonically through step `2000` (`1.6927 -> 1.4791`). Cutting steps by `~3–4x` and LR by `3x` while enforcing `ppl <= 22.0` risks underfitting SFT Q&A and `Final Answer:` formatting.
  5. **Training `10–15%` negative abstention pairs (`Exp-3`):** On `14.20M` core params, training explicit refusal (`"The provided context does not contain..."`) on `Context:` inputs risks **over-abstention** when `Context:` has partial/indirect clues, while `Exp-4`'s retrieval threshold (`min_score` + `min_coverage >= 0.50`) already handles abstention deterministically via `ctx=None` fallback.
  6. **`no_repeat_ngram_size=3` (vs `4`) (`Exp-5`):** As Agent 4 noted, `size=3` breaks valid repeated math expressions (`"= 2 *"` / `"Step 1:"`); even `size=4` must be verified not to block repeated multi-step algebraic patterns.
- **Observed behavior:** Individual specialist fixes pull in competing directions (e.g., aggressive synthetic drills + high LR vs low LR + short horizon; strict abstention training vs strict retrieval gating).
- **Why it matters:** Applying uncalibrated fixes simultaneously could trade looping/off-topic RAG for underfit Q&A, impoverished CS/science training coverage, or over-abstention.
- **Root cause confidence:** **Confirmed** (structural trade-offs verified in code and configs).
- **Recommended fix:**
  1. Restrict decontamination strictly to **question/prompt similarity** against `SFT_QA_PROMPTS` + `gsm8k_test` (do NOT purge basic STEM concepts from `response` or `stem_replay` based on `STAGE1_CONTINUATION_PROMPTS` like `"the water cycle"`).
  2. Run `Exp-0` before finalizing `smoltalk` filter thresholds (`max_response_chars`, `data-analysis` share).
  3. Keep `Exp-3` abstention optional/minimal (`0–5%`) if `Exp-4` handles rejection via calibrated BM25 gating (`ctx=None`).
  4. Gate `Exp-5` `no_repeat_ngram_size=4` strictly on zero `gsm8k_test` / `math` regression relative to `rep_penalty=1.0`.
- **Expected impact:** Protects Stage-1 STEM coverage, math derivation syntax, and Mode A accuracy while eliminating known defects.
- **Verification test:** Check retained `smoltalk` topic/CS yield, verify `"Photosynthesis"`/`"Water cycle"` training coverage is non-zero after decontamination, and compare `Exp-5` vs `rep_penalty=1.0` on `math` + `gsm8k_test`.

---

## 5. Single-Variable Experiment Isolation Audit (`Exp-0`–`Exp-5`)

### Challenge 8 — `Exp-1` (and `Exp-2`–`Exp-5`) Bundle Multiple Causal Variables Under a Single Experiment Label
- **Finding:** While `RECOMMENDED_IMPROVEMENT_PLAN.md:27` states `"Every training/evaluation experiment below isolates strictly ONE major variable relative to its immediate predecessor"`, **`Exp-1` bundles at least five independent dataset/code variables**—and `Exp-2`, `Exp-3`, and `Exp-4` also bundle multiple sub-changes.
- **Severity:** **Critical** (for experimental rigor before Milestone 6B execution)
- **Evidence (`RECOMMENDED_IMPROVEMENT_PLAN.md:43-105`):**
  - **`Exp-0` (lines 31–39):** Read-only baseline on existing checkpoints + Drive JSONL stats. **Genuinely isolated (0 training variables).**
  - **`Exp-1` (lines 43–56):** Claims `"Single major variable: SFT Dataset (edu-sft-v4-ungrounded)"`, but simultaneously changes:
    1. **Grounding:** `grounded_fraction: 0.20 -> 0.0` (removing the `1,997` noisy BM25 pairs).
    2. **`smoltalk` curation & distribution:** drop `data-analysis`, drop multi-line code dumps, strip multi-word filler & trailing `?`, cap response `<=600–750` chars, increase `shuffle_buffer_size` `500 -> >=5000`, cap `smoltalk <= 45%` train tokens.
    3. **Math curriculum & cleaner:** preserve solitary `<<calc>>` tags, switch GSM8K filtering to token budget, AND inject `3k–5k` new synthetic 1–2 step arithmetic/algebra drills.
    4. **`stem_replay` sampling & EOS:** switch from `1,200` `openstax`-head (`6.28%`) to `~10%` multi-source reservoir sampling, preserve `\n\n`, AND remove `<|eos|>` from truncated snippets (which requires modifying `SFTDataset` in `nexus/data/sft.py:429`, contradicting §3 line 113 `"What Should NOT Be Changed"`).
    5. **Decontamination & dedup:** canonicalize `ExactDeduplicator`/`assign_split` and add `gsm8k_test`/Stage-1 `val`/paraphrase filtering.
  - **`Exp-2` (lines 60–68):** Bundles LR (`1.2e-4 -> 4e-5`), horizon (`2,000 -> ~500–600` steps / `1.5–1.75` epochs), effective batch (`32 -> 64` via token-normalized `grad_accum=2`), and checkpoint selection (`stage1_retention <= 22.0`), while line 17 mentions raising replay to `15–20%` (contradicting line 62's note to keep `Exp-1` dataset fixed first).
  - **`Exp-3` (lines 72–80):** Bundles positive `(Context, Q, Grounded A)` pairs (`~15%`) with negative-context abstention pairs (`~3%` vs table's `10–15%`).
  - **`Exp-4` (lines 84–92):** Bundles corpus rebuild (`fineweb-edu` + full-doc chunking + dedup), tokenization/stopwords/stemming/bigrams, `min_score` + `min_coverage >= 0.50`, and math-query RAG exclusion (acceptable in one stage only if sub-ablated in CPU eval).
  - **`Exp-5` (lines 96–104):** Bundles `no_repeat_ngram_size=4` / frequency penalty + `effective_max_new` bound with `extract_numeric_final_answer` hardening (safe if `Exp-0` already evaluates with hardened extractor separately).
- **Observed behavior:** If `Exp-1` succeeds or regresses, `5` confounded interventions make it impossible to tell whether removing `1,997` noisy `Context:` pairs alone sufficed, whether `3k–5k` synthetic algebra drills caused `Stage-1` drift, or whether `SFTDataset` `<|eos|>` modifications helped or hurt.
- **Why it matters:** `scripts/prepare_sft.py:22` **already accepts `--grounded-fraction 0.0` with zero code changes**. Running `Exp-1` as a 5-way bundle wastes the cleanest causal ablation available in the codebase.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Tighten `Exp-1` into single-variable sub-steps (keeping `Exp-0` as Step 0, and keeping `SFTDataset` `<|eos|>` invariant intact):
  - **`Exp-1a` (Zero-code-change Grounding Isolation):** Rebuild `edu-sft-v3` with **`--grounded-fraction 0.0` ONLY** (identical `sft.py`, identical `smoltalk`/`gsm8k`/`stem_replay`, identical `training_20m_sft_v3.yaml`). Quantifies exact damage from the `1,997` noisy BM25 rows.
  - **`Exp-1b` (`smoltalk` Curation & Rebalancing Isolation):** From `Exp-1a`, apply ONLY `smoltalk` curation (`data-analysis`/filler/follow-up/code cleanup, `<=650` chars, `shuffle_buffer_size >= 5000`, `<=50%` token share) + canonical dedup/decontamination.
  - **`Exp-1c` (Math Scaffolding Isolation):** From `Exp-1b`, add ONLY the `<<calc>>` fix + curated 1–2 step arithmetic/algebra drills (`Final Answer: N`).
  - **`Exp-2` (Optimization Isolation):** Keep `Exp-1c` dataset 100% fixed (no replay % change in `Exp-2a`); test `lr=4e-5` + `1.5–2.0` epochs + retention-gated selection first, and only test `15–20%` multi-source `stem_replay` in `Exp-2b` if `ppl <= 22.0` is not met.
  - **`Exp-3a / Exp-3b`:** Test positive verified Mode B triples (`Exp-3a`) before adding negative abstention pairs (`Exp-3b`), if needed at all alongside `Exp-4`.
  - **`Exp-4`:** Report CPU retriever sub-ablations (corpus-only vs tokenizer+gate) separately.
- **Expected impact:** Each training run (`~10–13 min` on T4) cleanly isolates one causal mechanism, eliminating wasted iterations and misattributed gains.
- **Verification test:** Verify each experiment's diff touches only its single designated variable (`CLI flag` -> `smoltalk filter` -> `math split` -> `train config` -> `Mode B split` -> `retrieval` -> `decoding`).

---

## 6. Final Reviewer Verdict & Required Revisions

**Verdict: `APPROVED_WITH_REVISIONS`**

The Stage-6A diagnostic audit accurately identifies the primary structural drivers behind `nexus-20m-stem-sft-v3`'s failure—specifically `smoltalk` token dominance (`82.58%` of val tokens), unverified post-hoc BM25 grounding (`grounded=1997`), sequential `15k/25k` BM25 truncation (`0% fineweb-edu`) with `min_score=0.0` eval attachment, unanchored `3.35`-epoch SFT at `lr=1.2e-4` (`stage1_retention` `ppl 19.30 -> 28.63`), flat-set `rep_penalty=1.12` loop persistence, and the unimplemented `no_repeat_ngram_size=3` claim in `docs/EXPERIMENT_LOG.md`. **`Exp-0` (zero-training Drive evaluation & JSONL audit) is approved for immediate execution**, as it is strictly read-only and resolves the remaining Drive-gated unknowns.

However, **before executing `Exp-1` or accepting recovery gates**, the following revisions are required:

1. **Tighten `Exp-1` (and `Exp-2` / `Exp-3`) for true single-variable isolation (`RECOMMENDED_IMPROVEMENT_PLAN.md`):**
   - Split `Exp-1` into `Exp-1a` (`--grounded-fraction 0.0` only, zero code changes), `Exp-1b` (`smoltalk` curation/rebalancing + canonical dedup/decontamination), and `Exp-1c` (`<<calc>>` fix + 1–2 step math drills).
   - Remove the internal contradiction between `Exp-1` removing `<|eos|>` from `stem_replay` snippets (`line 51`) and §3 (`line 113`) preserving `SFTDataset` `<|eos|>` invariants (instead, keep `<|eos|>` on complete multi-paragraph Stage-1 segments or explicitly approve an `SFTDataset` schema change).
   - Reconcile `smoltalk` token ceiling (`<=45%` vs `<=50%` vs `<=55%`), `Exp-2` replay ratio (`10%` vs `15–20%`), and `Exp-3` abstention share (`3%` vs `10–15%`), and separate `Exp-3a` (positive Mode B) from `Exp-3b` (abstention).
2. **Correct epistemic & factual attribution (`RETRIEVAL_CONTEXT_AUDIT.md`, `ROOT_CAUSE_ANALYSIS.md`, `EXECUTIVE_SUMMARY.md`):**
   - Remove *"plant growth regression"* from Stage-3 `Observed Symptoms` (`ROOT_CAUSE_ANALYSIS.md:30`, `RETRIEVAL_CONTEXT_AUDIT.md:12`); only `4/10` collisions are logged in `ORIGINAL_REQUEST.md:21` and `docs/EXPERIMENT_LOG.md:20`.
   - Qualify local BM25 `score=5.41..8.91` as synthetic ~45-doc fixture scores, qualify `~5,681` active tok/step and `65.32%` masked compute as val-extrapolated (excluding `stem_replay`), fix `3.07M` -> `3.27M` embedding+pos params in `TRAINING_PIPELINE_AUDIT.md:52`, and qualify `stage1_retention` PPL drift as distribution/representation drift pending `Exp-0`'s Stage-1 Q&A baseline.
3. **Fix benchmark scorer false positives before gating `Exp-1+` (`run_diagnostic_benchmark.py`, `diagnostic_benchmark.json`):**
   - Remove bare `=` from math `instruction_adherence` (`line 109`); enforce `>= 3` items in `inst_01` `key_concepts`; separate instruction-following items from math `exact_match`; exclude prompt-echo terms from `relevance_terms`; clarify/harden `coherence` (`surface_fluency`); support reduced fractions (`5/2`) in `extract_numeric_hardened`; and align `score-transcripts` `repeat_4gram` tokenization with BPE subwords.
4. **Prevent decontamination & `<|eos|>` over-correction (`DATASET_QUALITY_AUDIT.md`, `TRAINING_PIPELINE_AUDIT.md`):**
   - Keep `<|eos|>` loss weight at `1.0x` (avoid `2x–5x` up-weighting) and limit decontamination to eval question phrasing / `gsm8k_test` problems so core STEM concepts (`photosynthesis`, `water cycle`) are not purged from `response` or `stem_replay`.

---

## 7. Post-Revision Verification & Final Sign-Off

**Verification Basis:** Independent re-inspection of all 4 specialist reports (`DATASET_QUALITY_AUDIT.md`, `TRAINING_PIPELINE_AUDIT.md`, `RETRIEVAL_CONTEXT_AUDIT.md`, `EVALUATION_GENERATION_AUDIT.md`), all 3 synthesis reports (`ROOT_CAUSE_ANALYSIS.md`, `RECOMMENDED_IMPROVEMENT_PLAN.md`, `EXECUTIVE_SUMMARY.md`), `stage6a_v2` benchmark artifacts (`diagnostic_benchmark.json`, `run_diagnostic_benchmark.py`, `benchmark_local_verification.json`), live execution of `run_diagnostic_benchmark.py --mode self-test`, and `git status --short` (`?? STAGE6A_ACCURACY_AUDIT/`, zero existing repo files modified).

| Required Revision | Verification Outcome | Verified Evidence Across Revised Artifacts |
| :--- | :--- | :--- |
| **1. Single-Variable Isolation & Reconciled Targets (`RECOMMENDED_IMPROVEMENT_PLAN.md`)** | **Resolved** | `Exp-1` split cleanly into `Exp-1a` (`--grounded-fraction 0.0` only, zero code changes), `Exp-1b` (`smoltalk` curation + `<=50%` token balance + question-only decontam), and `Exp-1c` (`<<calc>>` fix + disjoint math drills); `Exp-2` split into `Exp-2a` (fixed `Exp-1c` dataset) and conditional `Exp-2b` (`15–20%` complete-passage `stem_replay` preserving `SFTDataset` `<|eos|>`); `Exp-3` split into `Exp-3a` (positive Mode B) and conditional `Exp-3b` (`0–5%` abstention); `smoltalk <= 50%` ceiling reconciled across all docs. |
| **2. Epistemic & Factual Attribution (`RETRIEVAL_CONTEXT_AUDIT.md`, `ROOT_CAUSE_ANALYSIS.md`, `TRAINING_PIPELINE_AUDIT.md`, `DATASET_QUALITY_AUDIT.md`, `EXECUTIVE_SUMMARY.md`)** | **Resolved** | `"Plant growth regression"` removed from logged Stage-3 symptoms and accurately separated as a synthetic ~45-doc local-fixture vulnerability (`score=5.41..8.91`); `4/10` logged collisions preserved; `~5,681` active tok/step, `65.32%` masked compute, and `~76.7%–77.1%` train token share qualified as val-extrapolated; `3.07M` corrected to `3.27M` (`3,072,000` tok + `196,608` pos); `stage1_retention` PPL jump (`19.30 -> 28.63`) framed as Confirmed Distribution/Representation Drift & Likely Forgetting pending `Exp-0`; Stage-2 vs Stage-3 `shuffle_buffer_size` (`0` vs `500`) clarified. |
| **3. Benchmark Scorer Hardening (`stage6a_v2`: `run_diagnostic_benchmark.py`, `diagnostic_benchmark.json`, `benchmark_local_verification.json`)** | **Resolved** | Live `--mode self-test` run reproduced `benchmark_local_verification.json` identically (`MATCH=True`): `17/17` hardened GSM8K extractor (vs `7/17` repo, including `5/2` and `x = 5/2`); `scorer_adversarial_checks.passed == true` (`5/5` probes: bare `=` removed from math `instruction_adherence`, `inst_01` requires `>=3` sources, prompt-echo excluded from `relevance_terms`, `off_topic_fluency_flag` caps `coherence <= 0.25`, `inst_05` word-limit violation fails `instruction_value_match`); math `exact_match_count=5` separated from `instruction_exact_count=3`; `--tokenizer-json` supported in `score-transcripts`. |
| **4. Prevent Decontamination & `<|eos|>` Over-Correction (`DATASET_QUALITY_AUDIT.md`, `TRAINING_PIPELINE_AUDIT.md`, `ROOT_CAUSE_ANALYSIS.md`, `RECOMMENDED_IMPROVEMENT_PLAN.md`)** | **Resolved** | `<|eos|>` loss weight explicitly fixed at `1.0x` (rejecting `2x–5x` up-weighting); decontamination restricted strictly to `q_key` / prompt similarity (`SFT_QA_PROMPTS` + `gsm8k_test`, not purging core STEM `response`/`stem_replay` via `STAGE1_CONTINUATION_PROMPTS`) with Stage-1 `val.jsonl` checked via `find_leakage == 0`. |

**Final Sign-Off Verdict: `APPROVED`**

All four required revisions from Section 6 are fully resolved and independently verified. There are zero remaining blockers in the Milestone 6A read-only diagnostic audit (`STAGE6A_ACCURACY_AUDIT/`). **`Exp-0` (read-only Drive checkpoint baseline & JSONL telemetry) is cleared to run first upon user approval, followed sequentially by `Exp-1a` (`--grounded-fraction 0.0` only) and the remaining single-variable experiments (`Exp-1b` -> `Exp-5`).**
