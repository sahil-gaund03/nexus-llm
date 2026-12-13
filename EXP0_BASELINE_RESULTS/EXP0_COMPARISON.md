# Exp-0: Stage-1 vs. Stage-3 Apples-to-Apples Comparison (`EXP0_COMPARISON.md`)

**Status:** `PARTIAL / BLOCKED — Live stage6a_v2 & gsm8k_test execution awaits Google Drive artifacts`  
**Rule:** Every metric not yet executed on Drive checkpoints is marked **`UNAVAILABLE (Drive checkpoint missing)`**. Pre-existing Colab log metrics from `experiments/logs/` are explicitly separated and identified as historical reference—not Exp-0 live runs.

---

## 1. Why Stage-1 vs. Stage-3 Q&A Was Never Comparably Measured Before

Inspection of `scripts/run_training.py` and `experiments/logs/` confirms three historical measurement gaps that Exp-0 is designed to close:
1. **`cmd_evaluate` skipped SFT Q&A & GSM8K for Stage-1 (`is_sft=False`):** `scripts/run_training.py:294-382` only runs `format_sft_prompt` Q&A (`SFT_QA_PROMPTS`), grounded Q&A, and `_evaluate_gsm8k_test` when `"sft_files" in manifest`. Stage-1 (`nexus_20m_stem_main_report.json`) only ran raw `QUALITATIVE_PROMPTS` without `Question:/Answer:` framing and ran zero `gsm8k_test` items.
2. **Mismatched Decoding Settings & Missing Metrics:** Stage-1's historical evaluation logged `max_new_tokens=48`, `temperature=0.6`, `top_k=25`, `repetition_penalty=1.15`, whereas Stage-3's `cmd_evaluate` hardcoded `max_new_tokens=192`, `temperature=0.0`, `repetition_penalty=1.12` on `qa_greedy` / `grounded_qa_samples`, and `repetition_penalty=1.0` inside `_evaluate_gsm8k_test` (while omitting `eos_completion_rate` and `repeat_4gram` on GSM8K).
3. **Only One Truly Identical Comparison Existed (`stage1_retention`):** The `stem_v3_main` validation shard set (`2,750,464` tokens, FP32) is the sole benchmark where both Stage-1 and Stage-3 `best_val.pt` were evaluated identically—showing Stage-3 regressed by **`+0.3940` nats (`+48.28%` perplexity drift: `19.3049 -> 28.6259`)**.

---

## 2. Stage-1 vs. Stage-3 Comparison Matrix

### 2.1 Identical Exp-0 Diagnostic Suite (`stage6a_v2`, `T=0.0`, `max_new_tokens=192`)

| Benchmark Subset & Metric | Stage-1 (`rep_penalty=1.0`) | Stage-1 (`rep_penalty=1.12`) | Stage-3 (`rep_penalty=1.0`) | Stage-3 (`rep_penalty=1.12`) | Delta (`Stage-3 - Stage-1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mode A (Closed-Book, 27 items)** | | | | | |
| - `correctness` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `relevance` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `instruction_adherence` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `eos_completion_rate` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `repeat_4gram` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `exact_match_accuracy_hardened` (5 math) | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| **Mode B (Verified Context, 27 items)** | | | | | |
| - `correctness` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `relevance` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `instruction_adherence` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `eos_completion_rate` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `repeat_4gram` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| **Continuation (6 items)** | | | | | |
| - `correctness` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `relevance` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `eos_completion_rate` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| - `repeat_4gram` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE (Drive checkpoint missing)` | `UNAVAILABLE` |
| **Hardened `gsm8k_test` (100 items, `T=0.0`)** | | | | | |
| - `exact_match_repo` | `UNAVAILABLE (Drive checkpoint missing)` | N/A (`gsm8k` uses `1.0`) | `UNAVAILABLE (Drive checkpoint missing)` *(Historical log: `0.02`)* | N/A (`gsm8k` uses `1.0`) | `UNAVAILABLE` |
| - `exact_match_hardened` (`17/17` extractor) | `UNAVAILABLE (Drive checkpoint missing)` | N/A | `UNAVAILABLE (Drive checkpoint missing)` | N/A | `UNAVAILABLE` |
| - `eos_completion_rate` / `repeat_4gram` / `final_answer_marker_rate` | `UNAVAILABLE (Drive checkpoint missing)` | N/A | `UNAVAILABLE (Drive checkpoint missing)` | N/A | `UNAVAILABLE` |

### 2.2 Locally Verified Historical Log Metrics (`experiments/logs/` — Pre-Existing Colab Runs)

| Validation Suite | Stage-1 (`nexus_20m_stem_main_report.json`) | Stage-3 (`nexus_20m_stem_sft_v3_report.json`) | Verified Delta (`Stage-3 vs Stage-1`) |
| :--- | :---: | :---: | :---: |
| **`stage1_retention` (`stem_v3_main` val shards, `2,750,464` tok)** | `val_loss = 2.960358` / `ppl = 19.3049` | `val_loss = 3.354312` / `ppl = 28.6259` | **`+0.3940` nats / `+48.28%` ppl drift (WORSE)** |
| **`sft_val` overall (`961` ex, `170,617` tok, `31` batches)** | `UNAVAILABLE (never run on Stage-1)` | `val_loss = 1.479130` / `ppl = 4.3891` | `UNAVAILABLE (no Stage-1 zero-shot baseline)` |
| **`sft_val` `smoltalk` (`616` ex, `140,904` tok, `82.58%`)** | `UNAVAILABLE` | `val_loss = 1.476120` / `ppl = 4.3759` | `UNAVAILABLE` |
| **`sft_val` `gsm8k` (`345` ex, `29,713` tok, `17.42%`)** | `UNAVAILABLE` | `val_loss = 1.493403` / `ppl = 4.4522` | `UNAVAILABLE` |
| **Historical `gsm8k_test` (`100` ex, repo extractor)** | `UNAVAILABLE (skipped when is_sft=False)` | `2 / 100` (`0.02`, no EOS/loop log) | `UNAVAILABLE` |

---

## 3. Error Attribution Matrix (Model vs. Extraction vs. Retrieval vs. Decoding)

| Observed Symptom | Model Error Contribution | Answer-Extraction Error Contribution | Retrieval Error Contribution | Decoding Error Contribution |
| :--- | :--- | :--- | :--- | :--- |
| **Basic science hallucinations** (*photosynthesis -> water*) | **Primary:** `14.20M`-core capacity + `+48.28%` Stage-1 distribution/representation drift (likely forgetting pending Exp-0) + `~77%` est. verbose `smoltalk` drowning STEM facts. | None (free-text conceptual evaluation). | **Amplifier in Mode B/grounded eval:** off-topic Stage-1 intros hijack attention. | Secondary: looping blocks coherent completion once initiated. |
| **Math collapse (`gsm8k_test = 2/100`, `2x + 5 = 15`)** | **Primary:** Zero 1-step algebra/arithmetic drills, solitary `<<calc>>` steps erased, `smoltalk` math format conflict, `8k` BPE digit fragmentation on `14.20M` core blocks. | **Confirmed Secondary (`7/17` vs `17/17`):** `extract_numeric_final_answer` misparses `150.0`, `+18`, `$ 150`, `$-50`, `**150**`, `5/2`, `10-5`, `.5`, comma-only strings. | **Eval-only Distortion (`grounded_qa`):** `cmd_evaluate` applies `min_score=0.0` BM25 to math (e.g., quadratic formula injected onto `2x + 5 = 15`). | Unlogged `rep_penalty=1.0` looping in `gsm8k_test` (`max_new_tokens=192`); flat `1.12` on `SFT_QA_PROMPTS`. |
| **CS & instruction failures** | **Primary:** `_strip_code_fences` raw inline syntax bleed + `data-analysis` complexity + multi-word filler + turn-1 follow-ups + `prompt=""` `stem_replay` conflict. | None for free-text; `stage6a_v2` isolates `inst_03`/`inst_05` strict JSON/max-word checks. | **Amplifier (`RAM vs storage`):** `0% fineweb-edu` in `15k/25k` BM25 matches `openstax` *capacitor energy storage*. | Premature/missing EOS or phrase loops violate `sentence_count` / `max_words` / JSON closing. |
| **Infinite phrase loops (`repeat_4gram=0.7619`/`0.9206`, `eos=False`)** | **Initiation:** Entropy collapse on drifted/weak topics + Stage-1 separator `<|eos|>` prior + `1,200` `900`-char `stem_replay` fragment stops + `228.7`-tok `smoltalk` length prior. | None. | Off-topic `Context:` distraction increases entropy collapse & repetition. | **Sustenance:** Missing `no_repeat_ngram_size` (despite `EXPERIMENT_LOG.md:20`) + flat `torch.unique` `rep_penalty=1.12` preserving argmax order inside cycles. |
| **Off-topic `Context:` in grounded QA (4/10 logged collisions)** | **Training Conditioning:** `1,997` `smoltalk` rows pair unverified BM25 `Context:` with independent answers and zero abstention examples, teaching the model to ignore or get hijacked by `Context:`. | None. | **Primary Trigger:** `15k/25k` sequential cutoff (`0% fineweb-edu`), `[:2]` intros only, `_tokenize_terms` dropping `x`/`5`/`2.5`, missing stopwords, `min_score=0.0`. | `grounded_qa_samples` hardcodes `rep_penalty=1.12` (`T=0.0`), sustaining loops when `Context:` derails generation. |
