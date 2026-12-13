# Stage-6A Dataset Quality Audit (`DATASET_QUALITY_AUDIT.md`)

**Role:** Agent 1 — Dataset Quality Researcher (Milestone 6A: Accuracy Recovery & Stage-3 Diagnostic Audit)  
**Audited Model & Run:** `nexus-20m` (`17,465,088` params; `14,195,712` core Transformer block params; `vocab_size=8,000` ByteLevel BPE `ae748482...`; `context_length=512`), Stage-3 run `nexus-20m-stem-sft-v3` (`git_commit=c30f702`, `2,000` steps, `best_val_loss=1.4791`, `perplexity=4.3891`, `gsm8k_test=2/100`).  
**Compliance Attestation:** Strictly read-only audit. Zero source files, configs, tokenizers, checkpoints, datasets, tests, or prior reports were modified; zero training runs or external downloads were initiated.

---

## 1. Executive Summary & Epistemic Boundary

Stage-3 (`edu-sft-v3`) resolved several Stage-2 infrastructure defects—specifically eliminating Stage-1 `train.jsonl` leakage into `sft_val.jsonl` (`0` replay rows in val), fixing the `\n\n` ByteLevel BPE boundary seam via `format_sft_prompt`, and enforcing `<= 513`-token filtering (`overlong_skipped=38`, `drop_truncated=True`) so kept examples preserve `<|eos|>`. Validation loss improved from `1.8064` (`ppl 6.09`) to `1.4791` (`ppl 4.39`).

However, forensic inspection of `nexus/data/sft.py`, `scripts/prepare_sft.py`, `nexus/retrieval.py`, `nexus/data/source.py`, `nexus/data/clean.py`, `nexus/data/deduplicate.py`, `nexus/evaluation/evaluate.py`, and `experiments/logs/nexus_20m_stem_sft_v3_report.json` reveals **nine data-pipeline, label-quality, decontamination, and capacity-alignment defects** that directly explain why the model still hallucinates basic science, scores `2%` (`2/100`) on `gsm8k_test`, ignores or misuses `Context:`, suffers `Stage-1` retention drift (`ppl 19.30 -> 28.63`), and loops on open-ended definitions:

1. **Synthetic Grounded Context Contamination (`Critical`):** `1,997` `smoltalk` examples (`16.6%` of `smoltalk`, `~10.4%` of training) attach post-hoc BM25 Stage-1 opening paragraphs to ungrounded Magpie answers that were generated **without** seeing `Context:`. Because `BM25PassageRetriever` indexes only the first 15,000 sequential `train.jsonl` docs (`openstax` + partial `khanacademy`, zero `auto_math_text`/`fineweb-edu`) with 37 stopwords and `min_matched_terms=3`, off-topic contexts are paired with unrelated targets—actively training the model to **ignore `Context:`**.
2. **Severe Token-Level Gradient Imbalance & `smoltalk` Register Mismatch (`High`):** Although `smoltalk` is `59.53%` of train examples (`11,384 / 19,122`), `per_source_validation` proves `smoltalk` averages `228.74` supervised tokens/example vs `86.12` for `gsm8k`. Consequently, **`smoltalk` drives `82.58%` of validation tokens and an estimated `~77.1%` of training supervised tokens** (val-extrapolated assuming unmeasured `stem_replay` length `~175` tok/ex), flooding a `14.20M`-core model with verbose, college-level Magpie essays (`data-analysis`, advanced math/stats), residual conversational filler, and un-fenced inline code dumps.
3. **GSM8K Format/Scaffold Deficits & Missing Elementary Algebra (`High`):** `gsm8k` (`6,883` kept of `7,473` raw; `~16.7%` of train tokens) strips `<<calc>>` equations cleanly when duplicated outside tags (`5 * 3 = <<5*3=15>>15`), but erases reasoning steps when equations appear only inside `<<...>>` (`Total is <<10+5=15>>15` -> `Total is 15`), conflicts with `smoltalk` math formatting (`Final Answer: N` vs LaTeX/prose), and provides zero 1-step algebra/arithmetic drills (e.g., `2x + 5 = 15`) suited to `14.20M` core blocks on an `8k` BPE without digit splitting.
4. **Why `decontaminated=0` Is Misleading (`High`):** `prepare_sft.py:49` passes only the 16 `QUALITATIVE_PROMPTS` to `decontaminate_prompts`—omitting `openai/gsm8k` `test` (`1,319` problems) and Stage-1 `val.jsonl`. Moreover, `_is_decontaminated` fails to catch common paraphrases (confirmed by read-only Python probe: `"Can you explain the Pythagorean theorem and give an example?" -> False`), never checks `stem_replay` or BM25 `Context:` passages, and carries an inverted docstring (`"""Return True if question stays clear..."""`).
5. **`stem_replay` Sequential `openstax`-Only Bias & Whitespace Flattening (`Medium`):** Reading the first `1,200` non-duplicate rows from sequentially written `stem_v3_main_data/splits/train.jsonl` draws **100% from `Cosmopedia openstax`** (0% `khanacademy`, 0% `auto_math_text`, 0% `fineweb-edu`), and `snap_to_sentence_limit` collapses `\n\n` headings into body text (`"Title: Cell Biology Cells are..."`) while omitting `stem_replay` from validation (`0` val rows) as `stage1_retention` degrades `+0.3939` nats (`ppl 19.30 -> 28.63`).

### Epistemic Boundary: Locally Verified Facts vs. Drive-Artifact-Gated Unknowns

| Epistemic Class | Source Basis | What Is Proven vs. Gated |
| :--- | :--- | :--- |
| **Locally Verified (Code, Configs, Logs & Probes)** | `nexus/data/*.py`, `nexus/retrieval.py`, `scripts/prepare_sft.py`, `scripts/run_training.py`, `configs/training_20m_sft_v3.yaml`, `nexus_20m_stem_sft_v3_report.json`, `nexus_20m_stem_main_report.json`, `tests/test_*.py`, read-only `.venv` Python probes | Exact dataset counts (`19,122` train / `961` val; `smoltalk=12,000`, `gsm8k=6,883`, `stem_replay=1,200`, `grounded=1,997`, `overlong_skipped=38`, `decontaminated=0`); per-source val tokens (`gsm8k=29,713` across `345`, `smoltalk=140,904` across `616`); exact formatting/masking/decontamination/BM25/seams behavior; `82.58%` val token dominance by `smoltalk`. |
| **Drive-Artifact-Gated (Absent Locally)** | `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_data/sft_{train,val}.jsonl`, `stem_v3_sft_v3_manifest.json`, `stem_v3_main_tokenizer/tokenizer.json`, `stem_v3_main_data/splits/train.jsonl` | Exact per-source breakdown of `overlong_skipped=38` and `rejected`; exact `smoltalk` category counts (`information-seeking` vs `reasoning` vs `math` vs `data-analysis`); exact rate of conversational filler/inline code/question-ending turn-1 hooks in the `12,000` `smoltalk` rows; exact off-topic rate among the `1,997` grounded training pairs; exact train token count of `stem_replay`. |

---

## 2. End-to-End Stage-3 Dataset Accounting (`edu-sft-v3`)

Reconstructed directly from `nexus/data/sft.py:165-392`, `scripts/prepare_sft.py:11-53`, `notebooks/nexus_colab_training.ipynb:582-610`, and `experiments/logs/nexus_20m_stem_sft_v3_report.json:19-60`:

| Source | Stream / Target (`prepare_sft.py`) | Kept Total | Val Count (`val_fraction=0.05`) | Train Count (Derived) | Train Example Share | Avg Val Supervised Tok/Ex (Measured) | Estimated Train Supervised Token Share | Formatting & Loss Masking (`sft.py`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`smoltalk`** (`HuggingFaceTB/smoltalk`, `smol-magpie-ultra`) | `target=12,000`, `shuffle_buffer_size=500`, cap `300,000` (breaks at `kept >= 12,000`) | `12,000` | `616` (`5.13%`) | `11,384` | **59.53%** | **`228.74`** (`140,904 / 616`) | **~77.1%** *(val-extrapolated est., `~2.60M` tok)* | `Question: {q}\nAnswer:` (or `Context: {ctx}\nQuestion: {q}\nAnswer:` for `1,997` rows) + ` {a}` + `<|eos|>`; prompt masked `-100`. |
| **`gsm8k`** (`openai/gsm8k`, `main/train`, `7,473` raw) | `target=7,000`, unshuffled (`shuffle_buffer_size=0`) | `6,883` (`590` filtered/skipped) | `345` (`5.01%`) | `6,538` | **34.19%** | **`86.12`** (`29,713 / 345`) | **~16.7%** *(val-extrapolated est., `~0.56M` tok)* | `Question: {q}\nAnswer:` + ` {clean_gsm8k_answer(a)}` (`\n\nFinal Answer: N`) + `<|eos|>`; prompt masked `-100`. |
| **`stem_replay`** (`stem_v3_main_data/splits/train.jsonl`) | `target=1,200`, sequential file prefix | `1,200` | **`0`** (`0.00%`, train-only) | `1,200` | **6.28%** | N/A (`<=900` chars ≈ `~150–200` tok) | **~6.2%** *(assumed `~175` tok/ex, `~0.18–0.24M` tok)* | `prompt=""`, `response=snap_to_sentence_limit(norm(text), 900)` + `<|eos|>`; zero prompt masking (all tokens after pos `0` supervised). |
| **Total** | `seed=42`, `ctx=512` (`span=513`) | **`20,083`** | **`961`** (`170,617` tok) | **`19,122`** | **100.00%** | **`177.54`** overall val | **~3.35M–3.40M tok/epoch** | `overlong_skipped=38`, `decontaminated=0`, `grounded=1,997`. |

---

## 3. Detailed Findings

### Finding 1 — Synthetic `Context:` Grounding (`grounded=1997`) Trains the Model to Ignore Provided Context
- **Finding:** Post-hoc BM25 attachment pairs potentially irrelevant Stage-1 opening paragraphs (`Context:`) with pre-existing `smoltalk` responses generated without that context.
- **Severity:** **Critical**
- **Evidence:**
  - `nexus/data/sft.py:191-193`: `retriever = BM25PassageRetriever.from_jsonl(replay_jsonl, max_docs=15_000)`.
  - `nexus/data/sft.py:251-265`: For `kind == "smoltalk"` (`rng.random() < 0.20`), queries `retriever.query(q_key, top_k=1, min_matched_terms=3)` and if `hits[0].score >= 8.0`, rewrites `prompt = format_sft_prompt(q_key, context=hits[0].text)` while keeping the original `smoltalk` `response` unchanged.
  - `nexus/data/source.py:267-272` & `scripts/validate_dataset.py:157-158`: Stage-1 `stem-v3-main` streams sequentially (`10,000` `openstax`, `12,000` `khanacademy`, `8,000` `auto_math_text`, `25,000` `fineweb-edu`). Consequently, `max_docs=15_000` in `train.jsonl` covers only `openstax` (`~9,500`) and part of `khanacademy` (`~5,500`), excluding all `auto_math_text` and `fineweb-edu` documents.
  - `nexus/retrieval.py:12-50, 136-139`: Indexes only the first 2 paragraphs (`[:2]`) and uses a 37-word `_STOPWORDS` set lacking common academic verbs/nouns (`"difference"`, `"between"`, `"example"`, `"calculate"`, `"using"`, `"number"`, `"function"`, `"system"`, `"data"`, `"value"`).
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:20`: `grounded=1997` (`16.64%` of `12,000` `smoltalk` rows; `~1,895` train + `~102` val).
  - `ORIGINAL_REQUEST.md:21`: Grounded evaluation samples retrieved `plant nutrition` for water cycle, `Mars watercourses` for ice floating, `capacitor energy storage` for RAM vs storage, and `quadratic formula` for `2x + 5 = 15`.
- **Observed behavior:** Whenever BM25 retrieves a tangential or off-topic opening paragraph (`score >= 8.0`, `>= 3` generic terms), `sft_train.jsonl` still supervises the original ungrounded `smoltalk` answer verbatim. Conversely, if adding `Context:` causes `tok_total > 513` (`sft.py:259-265`), the code silently falls back to the ungrounded prompt.
- **Why it matters:** ~10% of SFT training examples actively teach a `14.20M`-core model that `Context:` is irrelevant noise to be ignored in favor of parametric guessing—while providing zero examples of grounded extraction (copying/synthesizing facts strictly from `Context:`) and zero examples of abstention when `Context:` does not contain the answer. It also pollutes `per_source_validation["smoltalk"]` with `~102` unseparated grounded validation examples.
- **Root cause confidence:** **Confirmed** (code path in `sft.py:251-265` and `retrieval.py:12-140` is 100% deterministic; exact off-topic rate inside the `1,997` Drive rows is Drive-gated).
- **Recommended fix:**
  1. Never pair `Context:` with an ungrounded response unless high lexical/semantic answer overlap with `Context:` is verified (e.g., high containment of response content-words/entities inside `Context:`).
  2. Better: generate or curate true reading-comprehension `(Context, Question, Grounded Answer)` triples directly from the indexed Stage-1/OpenStax passages (plus ~10–15% negative-context abstention examples: `"The provided context does not contain enough information to answer this question."`).
  3. Separate `smoltalk_grounded` vs `smoltalk_ungrounded` in `source` labels and `per_source_validation`.
- **Expected impact:** Converts `Context:` from a noisy distractor into a reliable conditioning signal for grounded factual Q&A, directly mitigating parametric hallucination at `17.47M` scale.
- **Verification test:** Assert in a unit test that grounded training examples require minimum answer-to-context token overlap (or explicit abstention label when unmatched), and evaluate grounded vs ungrounded validation loss separately.

---

### Finding 2 — Severe Token-Level Imbalance (`smoltalk` ~77.1% Est. Train / 82.6% Val Tokens) & Unaligned Complexity
- **Finding:** `smoltalk` (`smol-magpie-ultra`) dominates gradient updates (estimated `~77.1%` of supervised training tokens) with verbose, college-level multi-domain synthetic prose, drowning out concise arithmetic (`gsm8k` `~16.7%` est.) and basic STEM definitions.
- **Severity:** **High**
- **Evidence:**
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:20, 45-59`: `smoltalk` validation averages `140,904 / 616 = 228.74` supervised tokens/example (`82.58%` of `170,617` val tokens) vs `gsm8k` averaging `29,713 / 345 = 86.12` (`17.42%` of val tokens)—a `2.66x` length ratio. Val-extrapolating those measured lengths to train (`11,384` `smoltalk`, `6,538` `gsm8k`, and assuming unmeasured `1,200` `stem_replay` rows average `~175` tokens within `<=900` chars) yields an estimated `~77.1%` `smoltalk`, `~16.7%` `gsm8k`, `~6.2%` `stem_replay` (exact `sft_train.jsonl` per-source token totals are Drive-gated).
  - `nexus/data/sft.py:29`: `_SFT_SMOLTALK_CATEGORIES = frozenset({"information-seeking", "reasoning", "math", "data-analysis"})`.
  - `nexus/data/sft.py:211-218, 237, 288-289`: Unlike Stage-2 (`shuffle_buffer_size=0`, where unshuffled stream prefix Sample docs 0–2 in `DATASET_QUALITY_REPORT.md:118` showed college-level calculus, 1,000-employee survey CIs, and conditional probability), Stage-3 added `shuffle_buffer_size=500` and a safety scan cap `raw_idx >= target * 25 = 300,000`. However, the loop exits as soon as `kept >= 12,000` (`sft.py:288-289`)—far before scanning `300,000` rows (typically `~25k–45k` prefix rows)—so a `500`-row buffer only locally permutes a narrow prefix of the `smol-magpie-ultra` stream.
  - `nexus/data/sft.py:100-110`: Extracts only the first `user -> assistant` turn of multi-turn conversations, risking turn-1 assistant follow-up prompts (`"Would you like me to..."`) before `<|eos|>`.
  - `nexus/model/transformer.py:109-113`: `F.cross_entropy(..., ignore_index=-100)` uses default `reduction="mean"` per micro-batch, weighting each example proportionally to its supervised token length.
- **Observed behavior:** A `14.20M`-core model spends over three-quarters of its SFT token budget imitating verbose Magpie conversational essays and `data-analysis` prose (`ppl 4.38` on `smoltalk`), rather than mastering elementary STEM facts, simple reasoning, and exact computation.
- **Why it matters:** Directly explains why `val_loss` drops smoothly to `1.4791` while basic science (`photosynthesis converts ... into water`), CS, and algebra fail: the loss is dominated by fluent Magpie scaffolding, and `14.20M` core parameters cannot absorb college-level `data-analysis`/calculus alongside elementary STEM and multi-step GSM8K in 2,000 steps.
- **Root cause confidence:** **Confirmed** (exact `82.58%` val token share is measured in `nexus_20m_stem_sft_v3_report.json`; `~77.1%` train token share is a val-extrapolated estimate assuming unmeasured `~175` tok/ex `stem_replay` length; exact `sft_train.jsonl` per-source token counts and `smoltalk` topic/difficulty mix in Drive JSONL are Drive-gated).
- **Recommended fix:**
  1. Remove `"data-analysis"` from `_SFT_SMOLTALK_CATEGORIES` (or restrict strictly to concise STEM/elementary-high-school Q&A) and cap `max_response_chars` for `smoltalk` tighter (e.g., `600–750` chars) or filter for concise, direct answers.
  2. Increase `shuffle_buffer_size` to `>= 5,000–10,000` (or pre-reservoir-sample across a wider stream window) and drop turn-1 responses ending with follow-up questions (`?`).
  3. Rebalance token budget (either via concise responses or source sampling/per-example loss normalization) so `smoltalk` contributes `<= 50%` of supervised training tokens and math/elementary reasoning is not drowned ~4.6:1.
- **Expected impact:** Aligns training signal with `nexus-20m`'s `14.20M`-core capacity and target elementary/high-school STEM domain.
- **Verification test:** Add manifest logging of per-source supervised token counts (`train_tokens_by_source`, `val_tokens_by_source`) and verify `smoltalk` token share is `<= 50%` and zero responses end with conversational assistant follow-up questions.

---

### Finding 3 — Incomplete `smoltalk` Filler Stripping & Raw Inline Code-Fence Leakage
- **Finding:** `_strip_filler_prefix` leaves multi-word conversational chatter intact, while `_strip_code_fences` strips Markdown ` ```lang ` delimiters without removing or formatting raw multi-line code blocks.
- **Severity:** **High**
- **Evidence:**
  - `nexus/data/sft.py:24-27, 52-54`: `_FILLER_PREFIX_RE = re.compile(r"^(?:sure|certainly|of course|great question|absolutely)[!,.: ]+", re.IGNORECASE)`.
  - `nexus/data/sft.py:23, 47-49`: `_CODE_FENCE_OPEN_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?")` and `_strip_code_fences` runs `.sub("", text).replace("```", "")`.
  - Read-only `.venv` probe output:
    - `_strip_filler_prefix("Sure, I'd be happy to help! Photosynthesis is...")` -> `"I'd be happy to help! Photosynthesis is..."`
    - `_strip_filler_prefix("Here is a simple explanation: ...")` -> `"Here is a simple explanation: ..."`
    - `_strip_code_fences("Here is Python:\n```python\ndef f(x):\n    return x + 1\n```\nDone.")` -> `"Here is Python:\ndef f(x):\n    return x + 1\nDone."`
- **Observed behavior:** Conversational filler clauses after an introductory word (`"I'd be happy to help!"`, `"Here's an explanation:"`, `"Let's break this down step by step."`) pass into training targets, and multi-line Python/SQL/JS code from `smoltalk` (`reasoning` / `data-analysis`) loses its code-fence boundaries and blends raw syntax into natural-language prose (or gets rejected when `> 1150` chars).
- **Why it matters:** Wastes scarce `512`-token context and `14.20M`-core capacity on chatty sycophancy and un-delimited code syntax, degrading concise STEM explanations and encouraging verbose rambling before `<|eos|>`.
- **Root cause confidence:** **Confirmed** (exact regex behavior verified via read-only Python probe; exact prevalence across the `12,000` Drive rows is Drive-gated).
- **Recommended fix:** Either filter out multi-line code-block responses (`"```" in a` when targeting conceptual STEM prose, while keeping plain-language algorithm explanations) or preserve clean code formatting intentionally if code generation is desired; expand filler/chat-opener stripping to full-sentence conversational preambles (`"I'd be happy to..."`, `"Here is..."`, `"Let's..."`) and reject responses ending with `"Let me know if..."` / `"Would you like..."`.
- **Expected impact:** Produces cleaner, direct, self-contained educational answers and reduces EOS delay caused by conversational sign-offs.
- **Verification test:** Unit test `extract_qa_pair` on synthetic Magpie responses with multi-word filler preambles, trailing assistant follow-up prompts, and fenced code blocks.

---

### Finding 4 — GSM8K `<<calc>>` Stripping, Math Format Conflict, and Missing Elementary/Algebra Drills (`gsm8k_test = 2%`)
- **Finding:** `clean_gsm8k_answer` can erase arithmetic expressions that appear only inside `<<...>>` tags, `gsm8k` (`16.7%` of train tokens) conflicts in answer format with `smoltalk` math, and the corpus contains zero 1-step algebra/arithmetic drills despite testing `2x + 5 = 15`.
- **Severity:** **High**
- **Evidence:**
  - `nexus/data/sft.py:21-22, 40-44`: `_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")`, `cleaned = _CALC_TAG_RE.sub("", text)`, `_GSM8K_FINAL_RE.sub(r"\n\nFinal Answer: \1", cleaned)`.
  - Read-only `.venv` probe output: `clean_gsm8k_answer("Total is <<10+5=15>>15 apples.\n#### 15")` -> `"Total is 15 apples.\n\nFinal Answer: 15"` (the operation `10+5=15` is deleted, leaving an unexplained jump to `15`).
  - `nexus/data/sft.py:88-89, 128`: `max_prompt_chars=380`, `max_response_chars=1150`, `len(a) < 20`. Out of `7,473` raw `openai/gsm8k` `train` rows, `6,883` were kept (`590` rows / `7.9%` dropped).
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:67-72`: `gsm8k_test` = `2 / 100` (`0.02` exact match) even though `gsm8k` `val_loss = 1.4934` (`ppl = 4.4522`).
  - `ORIGINAL_REQUEST.md:21`: Model fails elementary 1-variable algebra (`2x + 5 = 15` -> `x = 15`, `x = 5/2`).
- **Observed behavior:** Teacher-forced `gsm8k` perplexity is low (`4.45`), yet generative exact-match on `gsm8k_test` is `2%` and even 2-step linear equations fail.
- **Why it matters:** Multi-step GSM8K word problems (typically 3–8 arithmetic operations with multi-digit numbers) are far beyond what a `14.20M`-core model with `8k` ByteLevel BPE (no digit splitting) can learn reliably from `6,538` examples (`~3.35` epochs) without simpler arithmetic/algebra scaffolding. Meanwhile, `smoltalk` math uses conversational/LaTeX answers (`\boxed{}`, prose) without `Final Answer: N`, diluting the output contract (`extract_numeric_final_answer` in `evaluate.py:144` falls back to last number if `Final Answer:` is absent).
- **Root cause confidence:** **Confirmed** for regex/filtering/token-share/capacity mismatch; **Likely** for exact proportion of `gsm8k` rows losing equations via `<<...>>` (Drive-gated).
- **Recommended fix:**
  1. When stripping `<<expr=val>>val`, inspect whether `expr` already appears immediately before `<<`; only strip `<<...>>` when redundant, or normalize to `(expr = val)` rather than deleting solitary `<<expr=val>>` equations.
  2. Add a curated synthetic/open-licensed **basic arithmetic & 1–2 step algebra** split (e.g., 3,000–5,000 concise step-by-step problems covering `ax + b = c`, ratios, percentages, GCD, unit conversions, digit-by-digit carry/borrow) formatted with `\n\nFinal Answer: <N>`.
  3. Normalize `smoltalk` `math` answers (or exclude conflicting LaTeX-heavy math essays) so math tasks share a consistent concise step-by-step + `Final Answer:` contract.
- **Expected impact:** Gives `14.20M` core blocks a learnable curriculum from 1-step arithmetic/algebra up to short word problems, improving `2x + 5 = 15` accuracy and GSM8K `Final Answer:` adherence (though true multi-step GSM8K ceiling at `17.47M` without a calculator/tool will remain modest—see Q8 & Q10).
- **Verification test:** Unit test `clean_gsm8k_answer` on both redundant (`5*3=<<5*3=15>>15`) and non-redundant (`<<10+5=15>>15`) calculator tags; evaluate 1-step algebra and `gsm8k_test` exact match separately.

---

### Finding 5 — Decontamination Reports `0` Due to Narrow Reference Set, Missing Paraphrase Coverage, Bypassed Streams, and Inverted Docstring
- **Finding:** `decontaminated=0` in Stage-3 reflects a narrow, porous decontamination check rather than proven clean separation from evaluation benchmarks and validation splits.
- **Severity:** **High**
- **Evidence:**
  - `scripts/prepare_sft.py:49`: Passes only `decontaminate_prompts=QUALITATIVE_PROMPTS` (the 16 fixed strings in `nexus/evaluation/evaluate.py:10-32`). `openai/gsm8k` `test` (`1,319` questions) and Stage-1 `val.jsonl` are **not** included.
  - `nexus/data/sft.py:61-82, 245-247`: `_is_decontaminated` checks only `q_key` (never `response`) using `norm_ref in q_norm` (`len(norm_ref) >= 12`) or unigram Jaccard `>= 0.70`.
  - Read-only `.venv` probe output against `QUALITATIVE_PROMPTS`:
    - `'Can you explain the Pythagorean theorem and give an example?' -> False`
    - `'How can I calculate the greatest common divisor of 12 and 18?' -> False`
    - `'What is the difference between RAM and storage?' -> False`
    - `'Why do plants die in the dark?' -> False`
    - `'A car travels at 60 km/h for 2.5 hours. How far does it travel?' -> False`
    - `'Explain why ice floats on water.' -> False`
  - `nexus/data/sft.py:251-265, 299-328`: Neither BM25 `Context:` passages nor `stem_replay` snippets are passed through `_is_decontaminated`, nor checked against Stage-1 `val.jsonl`.
  - `nexus/data/sft.py:66`: Docstring reads `"""Return True if question stays clear of held-out eval prompts."""`, whereas the function returns `True` when contaminated (used as `if _is_decontaminated(...): continue` at line 245).
- **Observed behavior:** `decontaminated=0` logged at build time creates unwarranted confidence that training data has zero overlap with held-out benchmarks, while GSM8K `test`, Stage-1 `val.jsonl`, and paraphrases of `SFT_QA_PROMPTS` remain unchecked. Conversely, because `QUALITATIVE_PROMPTS` includes short `STAGE1_CONTINUATION_PROMPTS` (`"the water cycle"`, `15` chars; `"photosynthesis is"`, `17` chars; `"an algorithm is"`, `15` chars), substring matching drops unrelated training questions containing those phrases (e.g., `"What is the water cycle?" -> True`), and extending such filtering to `response` or `stem_replay` would purge core STEM curriculum explanations.
- **Why it matters:** Unchecked question-paraphrase contamination invalidates benchmark integrity on `SFT_QA_PROMPTS`, while missing `gsm8k_test` / Stage-1 `val.jsonl` checks violate strict train/test separation. Simultaneously, over-broad concept-phrase filtering against `STAGE1_CONTINUATION_PROMPTS` risks starving the model of foundational STEM explanations (`photosynthesis`, `water cycle`, `algorithm`), and the inverted docstring is a high-risk maintenance bug.
- **Root cause confidence:** **Confirmed** (verified directly in code and `.venv` probe; actual overlap count with `gsm8k_test` or paraphrases in Drive JSONL is Drive-gated).
- **Recommended fix:**
  1. Rename `_is_decontaminated` to `_is_contaminated` (fixing the inverted docstring) and restrict decontamination strictly to **question/prompt similarity** (`q_key` normalized n-gram/content-token overlap, e.g. stopword-filtered Jaccard `>= 0.50` or 4-gram/5-gram overlap) against **`SFT_QA_PROMPTS` + `openai/gsm8k` `test`**—do **NOT** filter `response` or `stem_replay` against `STAGE1_CONTINUATION_PROMPTS` (like `"the water cycle"` or `"photosynthesis is"`) so core STEM concepts are not purged.
  2. Enforce Stage-1 `val.jsonl` split-leakage exclusion (`find_leakage == 0`) on `stem_replay` and BM25 `Context:` passages rather than keyword/continuation-phrase blocking.
- **Expected impact:** Guarantees honest benchmark evaluation on held-out questions without purging core STEM curriculum coverage, and prevents future inverted-boolean bugs.
- **Verification test:** Unit test verifying `_is_contaminated` flags all 6 `SFT_QA_PROMPTS` paraphrases and rejects an injected `gsm8k_test` question on `q_key`, while retaining legitimate STEM `response` and `stem_replay` passages covering `"photosynthesis"` and `"the water cycle"`.

---

### Finding 6 — Exact-Only Deduplication Allows Case/Punctuation Variants and Near-Duplicate Split Leakage
- **Finding:** `ExactDeduplicator` and `assign_split` hash only exact case- and punctuation-sensitive whitespace-collapsed `q_key`, permitting near-identical questions to appear in both `sft_train.jsonl` and `sft_val.jsonl`.
- **Severity:** **Medium**
- **Evidence:**
  - `nexus/data/deduplicate.py:10-30`: `text_digest` runs `_WS_COLLAPSE_RE.sub(" ", text).strip()` and hashes UTF-8 bytes—preserving uppercase/lowercase and trailing punctuation (`?` vs `.` vs none).
  - `nexus/data/sft.py:187, 248, 273`: Uses `prompt_dedup = ExactDeduplicator(normalize_whitespace=True)` on `q_key`, then `assign_split(text_digest(q_key).hex(), seed=seed, val_fraction=val_fraction)`.
  - `nexus/data/sft.py:313`: Deduplicates `stem_replay` by `snippet` (`<= 900` chars) against `prompt_dedup`, which never catches full-document overlap or near-duplicate Stage-1 web pages (`FineWeb-Edu` / `Cosmopedia`).
- **Observed behavior:** Identical `q_key` strings are deduped before `assign_split`, but `"What is photosynthesis?"`, `"what is photosynthesis?"`, `"What is photosynthesis"`, and `"Can you explain photosynthesis?"` receive different SHA-256 digests and can land in opposite splits (`train` vs `val`) or both remain in `train`.
- **Why it matters:** Inflates validation fluency slightly when near-identical prompts span `train` and `val`, and wastes scarce SFT capacity on redundant synthetic phrasings.
- **Root cause confidence:** **Confirmed** (code-verified; exact near-duplicate rate in the `20,083` Drive rows is Drive-gated).
- **Recommended fix:** Normalize `q_key` for deduplication and `assign_split` via lowercase alphanumeric canonicalization (`" ".join(_WORD_RE.findall(q_key.lower()))`), plus 5-gram MinHash/SimHash near-duplicate filtering across `smoltalk` and `stem_replay`.
- **Expected impact:** Prevents case/punctuation/near-duplicate leakage across `sft_train` and `sft_val` and increases effective topic diversity per step.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying `"What is DNA?"` and `"what is dna"` are caught as duplicates (or assigned to the same split if retained).

---

### Finding 7 — `stem_replay` Draws 100% From `Cosmopedia openstax`, Collapses Paragraphs, and Fails to Prevent Stage-1 Forgetting
- **Finding:** `stem_replay` (`1,200` train-only rows) reads sequentially from the head of `stem_v3_main_data/splits/train.jsonl`—sampling exclusively `openstax`—while `snap_to_sentence_limit` flattens headings/newlines and Stage-1 retention still degrades by `+9.33` PPL.
- **Severity:** **Medium**
- **Evidence:**
  - `nexus/data/sft.py:299-312`: Opens `replay_jsonl` (`stem_v3_main_data/splits/train.jsonl`) and takes the first `1,200` qualifying lines sequentially, running `snap_to_sentence_limit(normalize_text(text, strip_boilerplate=True), max_chars=900)`.
  - `nexus/data/source.py:267-272` & `scripts/validate_dataset.py:157-158`: Stage-1 `train.jsonl` is written by `stream_sources_sequentially` starting with `10,000` `openstax` rows (~`9,500` in `train.jsonl`). Thus the first `1,200` lines of `train.jsonl` are **100% `openstax`**, containing **0%** `khanacademy`, `auto_math_text`, or `fineweb-edu`.
  - `nexus/retrieval.py:57-68`: `snap_to_sentence_limit` executes `cleaned = " ".join(text.split())`, erasing all `\n\n` paragraph breaks and merging headings into the first sentence (confirmed via `.venv` probe: `'Title: Cell Biology\n\nCells are...'` -> `'Title: Cell Biology Cells are...'`), and `rfind(". ")` can snap on abbreviations (`"Fig. "`, `"Dr. "`).
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:61-66` vs `nexus_20m_stem_main_report.json:58-59`: `stage1_retention` `val_loss` degraded from `2.9604` (`ppl 19.30`) to `3.3543` (`ppl 28.63`, `+0.3939` nats).
- **Observed behavior:** `stem_replay` injects flattened, `openstax`-only unprompted prose openings (`prompt=""`) with `<|eos|>` after `<= 900` chars (`~6.2%` of train tokens), yet fails to protect `auto_math_text`, `khanacademy`, and `fineweb-edu` retention (`ppl 19.30 -> 28.63`), while still reinforcing unprompted essay continuation (`Stage-1` continuation mode without an explicit delimiter).
- **Why it matters:** Unprompted `prompt=""` replay competes with Q&A/EOS conditioning while failing to cover 3 of the 4 Stage-1 pretraining sources.
- **Root cause confidence:** **Confirmed** (source ordering in `train.jsonl` is guaranteed by `stream_sources_sequentially`; exact `openstax` header patterns in those `1,200` lines are Drive-gated).
- **Recommended fix:** Reservoir-sample `stem_replay` uniformly across the entire Stage-1 `train.jsonl` (covering all 4 sources), preserve `\n\n` paragraph breaks instead of `" ".join(text.split())`, and wrap continuation replay in an explicit prefix (or separate continuation tag/format) rather than `prompt=""` ending abruptly with `<|eos|>` after 1–2 opening paragraphs.
- **Expected impact:** Balanced Stage-1 retention across math/web/textbook domains without corrupting zero-prompt Q&A stopping behavior.
- **Verification test:** Unit test verifying `stem_replay` draws from multiple positions/sources in a multi-source `replay_jsonl` and preserves `\n\n` paragraph structure.

---

### Finding 8 — `overlong_skipped=38` & Silent Fallback on Grounded Length Budget Bias Dataset Lengths
- **Finding:** While Stage-3 eliminates silent `<|eos|>` stripping (`drop_truncated=True`, `overlong_skipped=38`), grounded examples exceeding `513` tokens silently revert to ungrounded prompts, and `gsm8k` drops `590` raw rows (`7.9%`) under uncalibrated character bounds.
- **Severity:** **Medium**
- **Evidence:**
  - `nexus/data/sft.py:88-89, 126-129`: `max_prompt_chars=380`, `max_response_chars=1150`, `len(q) >= 10`, `len(a) >= 20`.
  - `nexus/data/sft.py:259-265`: If `len(encode_fn(candidate_prompt)) + len(encode_fn(response)) + 1 > 513`, the `if` fails silently—leaving `prompt` ungrounded and keeping the row without incrementing `grounded_count` or logging a fallback count.
  - `nexus/data/sft.py:266-270`: Only `38` candidates (`0.19%` of `20,121`) hit `tok_total > 513` (`overlong_skipped=38`), because `380 + 1150` chars already pre-filtered most long answers—while `gsm8k` stopped at `6,883 / 7,473` (`590` dropped, short of `target=7,000`).
  - `nexus/data/sft.py:412-445`: `SFTDataset` enforces `drop_truncated=True` and tracks `self.dropped_overlong` and `self.skipped_short`, guaranteeing `<|eos|>` is present in `targets` for every loaded example.
- **Observed behavior:** Grounded examples are systematically biased toward shorter `smoltalk` responses (since longer valid responses + `<=750`-char `Context:` exceed `513` tokens and silently revert to ungrounded), and `gsm8k` drops both ultra-concise (`<20` chars) and longer multi-step (`>1150` chars) solutions via character heuristics rather than token budget.
- **Why it matters:** At `context_length=512` on an `8k` BPE, character thresholds (`380/1150`) are noisy proxies for token length, silently skewing both grounded response lengths and `gsm8k` yield (`6,883` vs `7,473`), though `<|eos|>` truncation itself is now cleanly prevented (`dropped_overlong=0` on built files). Note that **EOS non-stopping in Stage-3 evaluation** (`eos=False` on `water cycle` / `ice floating`) is therefore NOT caused by missing `<|eos|>` in training data—it is caused by `14.20M` repetition loops and `smoltalk` multi-paragraph/continuation verbosity (plus decoding/training dynamics audited by Agents 2 & 4).
- **Root cause confidence:** **Confirmed** (code-verified; exact per-source breakdown of `overlong_skipped=38` and `rejected` counts is Drive-gated in `stem_v3_sft_v3_manifest.json`).
- **Recommended fix:** Filter Q&A lengths primarily by exact tokenized budget (`<= 513`) rather than tight character cutoffs (`1150` / `len(a) >= 20` on `gsm8k`), cap retrieved `Context:` passages at `<= 400–500` chars (`~100–130` tokens) so grounded answers fit comfortably inside `512` tokens, and log per-source `overlong_skipped` and `grounded_budget_fallbacks` in the manifest.
- **Expected impact:** Recovers dropped `gsm8k` problems and prevents length bias between grounded and ungrounded examples.
- **Verification test:** Assert `manifest["rejected"]` and `overlong_skipped` are tracked per source in `build_sft_corpus` and verify `SFTDataset.dropped_overlong == 0` on produced JSONLs.

---

### Finding 9 — Train/Val Split Logic Is Leak-Free for `stem_replay` and Exact Q&A, Though `val` Masks Grounded vs Ungrounded `smoltalk`
- **Finding:** Stage-3's split mechanism (`assign_split` on `text_digest(q_key).hex()` + train-only `stem_replay`) accurately fixes Stage-2's `172`-row leakage, yielding `345/6883 = 5.01%` GSM8K and `616/12000 = 5.13%` SmolTalk in `sft_val.jsonl`, but pools grounded and ungrounded SmolTalk in validation.
- **Severity:** **Low**
- **Evidence:**
  - `nexus/data/sft.py:273, 299-328`: `assign_split(text_digest(q_key).hex(), seed=42, val_fraction=0.05)` splits `smoltalk` and `gsm8k`, while `stem_replay` writes strictly to `f_train`.
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:20-22, 45-60`: `val_examples = 961 = 345 (gsm8k) + 616 (smoltalk) + 0 (stem_replay)`. Binomial expectation for `12,000 * 0.05 = 600` (`σ = 23.87`, `616` is `+0.67σ`) and `6,883 * 0.05 = 344.15` (`σ = 18.08`, `345` is `+0.05σ`).
  - `nexus/evaluation/evaluate.py:126-136`: `evaluate_sft_sources` groups strictly by `row["source"]`, which is `"smoltalk"` for both grounded (`~102` val rows) and ungrounded (`~514` val rows) examples.
- **Observed behavior:** `sft_val.jsonl` has zero `stem_replay` leakage (`0` vs Stage-2's `172`), `5.01%`/`5.13%` match `val_fraction=0.05` within `< 0.7σ`, and `qa_only` is omitted solely because 100% of `val` rows are Q&A (`evaluate.py:134`). However, `smoltalk` validation loss (`1.4761`) averages `~83%` ungrounded and `~17%` noisy-context grounded examples together.
- **Why it matters:** Hides whether `Context:` actually helps or hurts NLL on `sft_val.jsonl` (though note: even grounded `val` loss is tainted by Finding 1's ungrounded target responses!).
- **Root cause confidence:** **Confirmed**.
- **Recommended fix:** Tag grounded examples with `"source": "smoltalk_grounded"` (or `"grounded_qa"`) so `evaluate_sft_sources` reports ungrounded Q&A, grounded Q&A, and math separately.
- **Expected impact:** Makes validation telemetry diagnostic across all three task modes (`ungrounded Q&A`, `grounded Q&A`, `math`).
- **Verification test:** Verify `per_source_validation` contains separate keys for grounded vs ungrounded Q&A in `tests/test_sft_pipeline.py`.

---

## 4. Answers to Mandatory Technical Questions (Data Researcher Scope: Q1, Q4, Q8, Q10)

*(Note: `ORIGINAL_REQUEST.md` defines the 12 mandatory questions across all 5 audit agents; below are rigorous, data-grounded answers to Q1, Q4, Q8, and Q10 assigned to Agent 1.)*

### Q1 — Why does `nexus-20m-stem-sft-v3` fail on basic science, math, CS, instruction following, repetition, EOS stopping, and grounded context? (Data-Side Root Causes)
From the dataset perspective, four interacting defects drive these failures (complementing capacity/decoding factors audited by Agents 2–4):
1. **~77.1% (est.) SmolTalk token dominance & complexity mismatch (Finding 2):** `smoltalk` (`smol-magpie-ultra`) accounts for `82.58%` of validation tokens and a val-extrapolated `~77.1%` of training supervised tokens (`228.74` val tok/ex vs `86.12` for `gsm8k`, assuming `~175` tok/ex for `stem_replay`), training a `14.20M`-core model heavily on verbose college-level Magpie prose, residual chat filler, and un-fenced code rather than crisp, accurate elementary/high-school science & CS definitions.
2. **Counter-productive synthetic `Context:` grounding (Finding 1):** `1,997` `smoltalk` rows attach BM25 Stage-1 opening paragraphs post-hoc without updating the answer, actively training the model to ignore `Context:` and answer from noisy parametric priors.
3. **Math/EOS/Prose format conflicts (Findings 3, 4, 7):** `gsm8k` (`16.7%` of train tokens) teaches multi-step word problems with `Final Answer: N` (and some deleted `<<calc>>` steps), `smoltalk` teaches conversational/LaTeX math, and `stem_replay` (`6.2%`, 100% `openstax` flattened prose) teaches zero-prompt continuation ending in `<|eos|>` after `<=900` chars.
4. **EOS non-stopping is NOT missing `<|eos|>` in Stage-3 training data (Finding 8):** Unlike Stage-2, Stage-3 guarantees `<|eos|>` in `targets` (`overlong_skipped=38`, `drop_truncated=True`). Data-side EOS fragility instead comes from long verbose `smoltalk` targets (`228.7` avg tokens) and unprompted `stem_replay` continuation habits, compounded at decoding time by greedy `rep_penalty=1.12` still permitting 4-gram loops (`0.76`/`0.92` on water cycle/ice floating).

### Q4 — Are Stage-3 training labels accurate, clean, consistent, and useful?
**Partially—formatting and EOS integrity are clean, but label alignment and usefulness have critical flaws:**
- **Structurally clean:** `format_sft_prompt` (`Question: ...\nAnswer:` + `" "` prefix) is ByteLevel seam-invariant (`SEAM NO_CTX eq: True`, `SEAM CTX eq: True`), `SFTDataset` masks prompts accurately (`-100`) and guarantees `<|eos|>` in `targets`, and `sft_val.jsonl` has zero `stem_replay` leakage.
- **Substantively flawed on three fronts:**
  1. **Grounded labels (`1,997` rows) are misaligned (`Critical`):** The target `response` was NOT derived from `Context:`, teaching the model to ignore `Context:`.
  2. **`smoltalk` labels (`12,000` rows) are noisy/over-complex (`High`):** Multi-word conversational openers (`"I'd be happy to help!"`), potential turn-1 conversational follow-up questions, un-fenced raw code lines, and `data-analysis`/college-level topics reduce label precision for basic STEM Q&A.
  3. **Inconsistent math & `<<calc>>` labels (Finding 4):** Deleting solitary `<<10+5=15>>` tags removes intermediate reasoning steps, while `smoltalk` math vs `gsm8k` `Final Answer:` disagree on output formatting. *(Note: factual correctness of individual `smol-magpie-ultra` responses on Drive cannot be audited directly without Drive JSONLs, but Magpie synthetic data is known to contain verbosity and occasional hallucinations.)*

### Q8 — Why does `gsm8k_test` achieve only `2%` (`2/100`) exact match and why does basic math (`2x + 5 = 15`) fail? (Data-Side Causes)
1. **Zero elementary/1-step arithmetic & algebra foundation:** `edu-sft-v3` jumps straight into `6,883` multi-step `gsm8k` word problems (`3–8` chained steps with multi-digit arithmetic) with zero 1-step linear equations (`2x + 5 = 15`), basic arithmetic tables, or simple unit-conversion drills.
2. **Low token weight & epoch exposure:** `gsm8k` is `34.2%` of examples (`6,538` train rows) but only an estimated **`~16.7%` of supervised training tokens** (val-extrapolated `~0.56M` tokens/epoch × `3.35` epochs ≈ `1.88M` token presentations across `2,000` steps).
3. **Conflicting math format & `<<calc>>` equation loss:** `smoltalk` (`~77.1%` est. train / `82.6%` val tokens) uses non-`Final Answer:` prose/LaTeX math, while `clean_gsm8k_answer` drops solitary `<<expr=val>>` equations and `len(a) < 20` drops the shortest/simplest GSM8K derivations.
4. **Hard interaction with `8k` BPE + `14.20M` core capacity:** Without digit splitting in the `8k` ByteLevel BPE (`ae748482...`), multi-digit numbers tokenize inconsistently across magnitudes, making 3–8 step mental arithmetic in `14.20M` core blocks fail despite low surface-template perplexity (`ppl 4.45`).

### Q10 — Are the dataset composition (~19k examples), diversity, and format complexity appropriate for a 17.47M-parameter model with 8k vocab and 512 context?
**No — the Stage-3 dataset asks too much breadth, verbosity, and multi-task format complexity of `14.20M` core Transformer block parameters (`17.47M` total, `3.27M` in embeddings):**
1. **Size (`19,122` examples, `~3.35–3.40M` supervised tokens) & horizon (`~3.35` epochs):** The total example count (`~19k`) is reasonable for SFT of a small model, **if** the data were tightly focused on one clean domain and concise format.
2. **Diversity & format complexity are misaligned:** Training simultaneously on four distinct task contracts—(a) verbose college-level Magpie essays/`data-analysis` (`228.7` tok/ex), (b) 3–8 step `gsm8k` word problems (`Final Answer:`), (c) noisy `Context:`-prefixed prompts whose answers ignore `Context:`, and (d) zero-prompt `openstax` prose continuation (`stem_replay`)—overwhelms `8` layers / `d_model=384`.
3. **Vocab (`8k`) & Context (`512`) constraints:** `8k` ByteLevel BPE expands technical STEM terms and fragments multi-digit arithmetic, while `<= 750`-char `Context:` passages consume ~`150–200` tokens of the `512` window, leaving tight headroom for long Magpie answers (forcing budget fallbacks).
4. **Right-sized target dataset for `nexus-20m`:** `~10k–15k` **concise, elementary/high-school STEM Q&A** pairs (`30–100` tokens/answer, zero filler, zero `data-analysis`/college proofs) + `~3k–5k` **1–2 step arithmetic/algebra & short word problems** + `~3k–5k` **genuinely context-derived grounded QA + abstention** pairs + `<= 5%` **multi-source Stage-1 replay**.

---

## 5. Ranked Data-Side Recommendations & Read-Only Drive Probes

### Prioritized Data Fixes (Strict Read-Only Audit — Recommendations Only)
1. **[P0 / Critical] Fix Grounded Training Data (`grounded=1997`):** Stop attaching post-hoc BM25 `Context:` to ungrounded `smoltalk` responses. Replace with verified `(Context, Question, Grounded Answer)` triples extracted directly from Stage-1 passages plus explicit `"cannot answer from context"` negative examples, and track `"grounded_qa"` as a separate `source` in validation.
2. **[P0 / High] Curate & Down-Weight `smoltalk` (`77% -> <=50%` tokens):** Remove `data-analysis`, filter for concise introductory/high-school STEM Q&A (`<= 600–750` chars), increase `shuffle_buffer_size >= 5000`, strip multi-word conversational preambles/follow-ups, and remove un-fenced raw code dumps.
3. **[P1 / High] Add 1–2 Step Arithmetic/Algebra & Fix `<<calc>>` Stripping:** Preserve non-redundant `<<expr=val>>` equations during GSM8K cleaning, unify math output around `Final Answer: <N>`, and add concise 1–2 step arithmetic/linear-algebra drills (`ax + b = c`, GCD, percentages, unit conversions).
4. **[P1 / High] Harden Decontamination & Canonical Deduplication:** Rename `_is_decontaminated` -> `_is_contaminated`, restrict question/prompt decontamination strictly to `SFT_QA_PROMPTS` + `openai/gsm8k` `test` with stopword-filtered paraphrase matching (`>= 0.50` content-word Jaccard / 4-gram overlap on `q_key`—never filtering `response` or `stem_replay` against `STAGE1_CONTINUATION_PROMPTS` so core STEM concepts are preserved), enforce Stage-1 `val.jsonl` split-leakage exclusion (`find_leakage == 0`) on `stem_replay` and `Context:`, and canonicalize `q_key` (lowercase alphanumeric) in `ExactDeduplicator` and `assign_split`.
5. **[P2 / Medium] Fix `stem_replay` Sampling & Formatting:** Reservoir-sample `stem_replay` across all 4 Stage-1 sources (`openstax`, `khanacademy`, `auto_math_text`, `fineweb-edu`) instead of taking the `openstax`-only head of `train.jsonl`, and preserve `\n\n` paragraph breaks.

### Read-Only Drive Probes (To Quantify Remaining Drive-Gated Unknowns)
If Google Drive (`/content/drive/MyDrive/nexus-llm-runs/`) is inspected later, run a read-only check on `stem_v3_sft_v3_data/sft_{train,val}.jsonl` and `stem_v3_sft_v3_manifest.json` to record: (1) `manifest["rejected"]` and per-source `overlong_skipped=38`; (2) `smoltalk` category distribution (`data-analysis` share) and multi-word filler / trailing-`?` rates; (3) exact lexical overlap (`answer` vs `Context:`) across the `1,997` grounded rows; and (4) `openai/gsm8k` `test` + `QUALITATIVE_PROMPTS` paraphrase overlap.
