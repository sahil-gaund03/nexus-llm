# Grounded Context & Retrieval Audit (`RETRIEVAL_CONTEXT_AUDIT.md`)

**Milestone:** 6A — Accuracy Recovery & Stage-3 Diagnostic Audit  
**Role:** Agent 3 — Grounded Context & Retrieval Researcher  
**Target System:** `nexus-20m` (`17,465,088` parameters; `14,195,712` core Transformer block params; `context_length=512`; Stage-3 run `nexus-20m-stem-sft-v3`)  
**Constraint Compliance:** Strictly read-only audit. Zero edits to source code, configs, tokenizers, datasets, checkpoints, or existing reports; zero training runs or replacement retrieval builds started. All local verification used read-only Python probes (`.venv\Scripts\python.exe`) on `nexus.retrieval` and `nexus.data.sft`.

---

## 1. Executive Summary

Stage-3 (`nexus-20m-stem-sft-v3`) introduced retrieval-augmented grounding both at SFT dataset build time (`grounded=1997` out of `12,000` SmolTalk examples in `edu-sft-v3`) and at evaluation time (`grounded_qa_samples` over the 10 `SFT_QA_PROMPTS` in `scripts/run_training.py`). When BM25 happens to retrieve a tightly on-topic passage (e.g., DNA in cells, `docs/EXPERIMENT_LOG.md:20`), the `17.47M` model produces accurate, EOS-stopped biology (`repeat_4gram=0.0273`). However, `ORIGINAL_REQUEST.md:21` and `docs/EXPERIMENT_LOG.md:20` explicitly log **4/10** Stage-3 grounded collisions where the retriever attaches blatantly off-topic `Context:` passages: **plant nutrition/nutrients** for *"Explain the water cycle."*, **Mars watercourses** for *"Why does ice float on liquid water?"*, **capacitor energy storage** for *"Explain the difference between RAM and storage."*, and **quadratic formula** for *"Solve for x: 2x + 5 = 15."*. In addition, our synthetic ~45-doc local fixture probe reproduces a 5th collision mechanism—**plant growth regression** for *"Why does a plant die if placed in a dark closet for weeks?"* (with `score=5.41..8.91` across these synthetic distractors), representing a verified retriever vulnerability rather than a logged Colab Stage-3 output.

Code-level inspection and read-only BM25 probes prove that these failures are **systematic and deterministic**, driven by six compounding defects across corpus construction, tokenization, score thresholding, SFT pairing, and evaluation:

1. **Sequential Truncated Corpus Excluding FineWeb-Edu & Body Paragraphs (`RC-3`):** Stage-1 `stem_v3_main_data/splits/train.jsonl` (`52,012` docs) was written sequentially (`openstax` -> `khanacademy` -> `auto_math_text` -> `fineweb-edu`). `BM25PassageRetriever.from_jsonl` reads only the first `15,000` lines during SFT training (`nexus/data/sft.py:193`) and `25,000` lines during evaluation (`scripts/run_training.py:357`), indexing **zero `fineweb-edu` articles** (where concise encyclopedic definitions live) and **zero `auto_math_text` during training** (creating train/eval corpus skew). Worse, it indexes only the first two `\n\n` paragraphs (`txt.split("\n\n")[:2]`), where Cosmopedia `openstax`/`khanacademy` documents frequently contain narrative hooks or vignettes rather than definitions.
2. **Unthresholded Eval Retrieval (`min_score=0.0`, `min_matched_terms=2`) vs. Uncalibrated Training Filter (`RC-2`):** `BM25PassageRetriever.query` has **no `min_score` parameter**. Training uses `min_matched_terms=3, score >= 8.0` (`nexus/data/sft.py:256-257`), whereas `cmd_evaluate` drops to `min_matched_terms=2` with **zero score threshold** (`scripts/run_training.py:360-361`)—forcing top-1 attachment whenever any two unigrams overlap.
3. **Destructive Query Tokenization & Incomplete Stopwords (`RC-4`):** `_tokenize_terms` (`nexus/retrieval.py:53-54`) drops all length-1 tokens (`x`, `5`, `2.5` -> `[]`), lacks stemming/bigrams, and leaves generic prompt words (`difference`, `between`, `solve`, `find`, `work`, `weeks`) unstopped.
4. **Noisy, Unverified Training Grounding (`grounded=1997`) (`RC-1`, `RC-5`):** `build_sft_corpus` pairs BM25 hits against **independent `smol-magpie-ultra` responses** that were generated without seeing `Context:`, with zero semantic/answerability verification and zero negative ("ignore irrelevant context") training examples. Because `Context:` looks like Stage-1 Cosmopedia prose (`294.9M` pretraining tokens), on-topic `Context:` helps, but off-topic `Context:` hijacks the `14.20M`-core Transformer into keyword hallucination and looping.
5. **Conflated Grounded vs. Closed-Book Evaluation (`RC-6`):** Grounded rows are saved with `"source": "smoltalk"` (indistinguishable from closed-book rows in `evaluate_sft_sources`), and `cmd_evaluate` neither logs retrieval metadata (`score`, `matched_terms`, hit rate) nor separates oracle-context reader quality from retriever precision.

---

## 2. Epistemic Boundary (Verified Facts vs. Drive-Gated Artifacts)

| Evidence Basis | Verified Scope in This Audit | Drive-Gated Scope (Not Locally Present) |
| :--- | :--- | :--- |
| **Repository Source & Tests** | `nexus/retrieval.py`, `nexus/data/sft.py`, `nexus/data/source.py`, `scripts/prepare_sft.py`, `scripts/run_training.py`, `scripts/validate_dataset.py`, `nexus/evaluation/evaluate.py`, `notebooks/nexus_colab_training.ipynb`, `tests/test_retrieval.py`, `tests/test_sft_pipeline.py` | — |
| **Stage-1 & Stage-3 Logs** | `experiments/logs/nexus_20m_stem_main_report.json` (`52,012` train docs), `experiments/logs/nexus_20m_stem_sft_v3_report.json` (`grounded=1997`, `smoltalk=12000`, `val=961`), `docs/EXPERIMENT_LOG.md`, `ORIGINAL_REQUEST.md` | Full text of all `1,997` `Context:` pairs in `stem_v3_sft_v3_data/sft_{train,val}.jsonl` and full `eval_report.json` passage strings/scores on Drive |
| **Read-Only Local Probes** | `.venv\Scripts\python.exe` probes on `_tokenize_terms`, `BM25PassageRetriever`, `snap_to_sentence_limit`, and `format_sft_prompt` (`Mode A` & `Mode B` seam invariance) | Exact off-topic rate (`%` of `1,997` grounded training pairs whose `Context:` is unrelated to `response`) in `sft_train.jsonl` |

---

## 3. Deep-Dive Audit by Investigation Area

### 3.1 How the `1,997` Grounded Training Examples Are Built (`nexus/data/sft.py`)

In `notebooks/nexus_colab_training.ipynb:514, 603-609`, `scripts/prepare_sft.py` is invoked with `--grounded-fraction 0.20` and `--replay-jsonl .../stem_v3_main_data/splits/train.jsonl`. Inside `build_sft_corpus` (`nexus/data/sft.py:191-193, 251-277`):

1. **Corpus loaded (`sft.py:192-193`):** `BM25PassageRetriever.from_jsonl(replay_jsonl, max_docs=15_000)` indexes up to 2 opening paragraphs (`<=750` chars each) from only the **first `15,000` lines** of Stage-1 `train.jsonl`.
2. **Eligibility & random trigger (`sft.py:251-255`):** Only `kind == "smoltalk"` records are eligible (`gsm8k` and `stem_replay` are never grounded). With `rng.random() < 0.20`, `~2,400` of the `12,000` SmolTalk candidates trigger retrieval.
3. **Retrieval filter (`sft.py:256-257`):** `retriever.query(q_key, top_k=1, min_matched_terms=3)` is called, accepting the passage if `hits and hits[0].score >= 8.0`.
4. **Budget gate & silent fallback (`sft.py:258-265`):** `candidate_prompt = format_sft_prompt(q_key, context=hits[0].text)` is adopted **only if** `len(encode_fn(candidate_prompt)) + len(encode_fn(response)) + 1 <= 513`. Otherwise it silently falls back to the ungrounded `Question: ...\nAnswer:` prompt.
5. **Yield (`experiments/logs/nexus_20m_stem_sft_v3_report.json:20`):** **`1,997` of `~2,400` (`~83.2%`)** triggered SmolTalk candidates passed both `min_matched_terms=3, score >= 8.0` and the `513`-token budget—an extraordinarily high hit rate given that `smol-magpie-ultra` contains broad open-ended reasoning/math/data-analysis questions and `max_docs=15_000` contains only Cosmopedia `openstax` and half of `khanacademy`.
6. **Systematic vs. isolated mismatch:** Irrelevant pairing is **systematic, not isolated**, for three structural reasons:
   - **Independent answer provenance:** `response` is always the pre-existing `smol-magpie-ultra` assistant reply (`sft.py:109-115`), which was **never conditioned on `hits[0].text`**. There is zero check for answer overlap, semantic similarity, or entailment between `hits[0].text` and `(q_key, response)`.
   - **Long-query keyword collision:** `extract_qa_pair` allows `max_prompt_chars=380` (`sft.py:88`). Long SmolTalk questions contain 15–50 non-stopword tokens (many generic: `method`, `system`, `process`, `data`, `value`, `function`, `determine`, `example`). Matching any 3 generic words across ~30k Cosmopedia opening paragraphs routinely clears uncalibrated `BM25 >= 8.0`.
   - **Validation split mixing:** `assign_split(text_digest(q_key).hex(), ...)` (`sft.py:273`) runs *after* grounding, and line `276` writes `"source": "smoltalk"` (not `"smoltalk_grounded"`). Thus `~5%` (`~100` rows) of the `1,997` grounded pairs sit inside `sft_val.jsonl` mixed into the `"smoltalk"` validation metric (`1.4761`).

### 3.2 Inference-Time Retrieval Pipeline (`nexus/retrieval.py` & `scripts/run_training.py`)

| Pipeline Stage | Training Build (`sft.py:193, 256-263`) | Eval Inference (`run_training.py:357-362`, `notebook:812-813`) | Structural Defect |
| :--- | :--- | :--- | :--- |
| **Source JSONL** | `stem_v3_main_data/splits/train.jsonl` | `stem_v3_main_data/splits/train.jsonl` | Raw Stage-1 pretraining prose (narrative lessons), not curated definitions |
| **Document Cap (`max_docs`)** | `15,000` (`28.8%` of `52,012` docs) | `25,000` (`48.1%` of `52,012` docs) | Sequential order puts `fineweb-edu` (`25k`) at lines `~28.5k..52k` -> **0% `fineweb-edu` indexed in either train or eval**; `auto_math_text` is `0%` in train vs `~4.1k` docs in eval |
| **Chunking** | `txt.split("\n\n")[:2]` (`retrieval.py:137`) | `txt.split("\n\n")[:2]` | Only opening 2 paragraphs indexed; definitions in body (`[2:]`) invisible; narrative intros indexed |
| **Sentence Snap** | `max_passage_chars=750`, `<80` or `""` skipped | `max_passage_chars=750`, `<80` or `""` skipped | Returns `""` if first sentence `>750` chars (`retrieval.py:64-68`); splits on `"e.g. "` |
| **Query Cleaning** | `_tokenize_terms(q_key)` | `_tokenize_terms(qp)` | Drops `len <= 1` (`x`, `5`, `2.5` -> `[]`); no stemming; misses `"difference"`, `"between"`, `"work"`, `"solve"`, `"find"` |
| **Matching Gate** | `min_matched_terms=3`, `score >= 8.0` | `min_matched_terms=2`, **`min_score=None` (`0.0`)** | Eval accepts any 2-term unigram overlap regardless of score or query coverage |
| **Prompt Format** | `Context: {ctx}\nQuestion: {q}\nAnswer:` | `Context: {ctx}\nQuestion: {q}\nAnswer:` | Seam-invariant (`Mode B` verified `True`), but `Context:` (~170–220 tok) tightens `512` budget |

### 3.3 Root-Cause Trace of the 4 Logged Stage-3 Collisions & 5th Synthetic Fixture Vulnerability

Read-only execution of `_tokenize_terms` and `BM25PassageRetriever` (`.venv\Scripts\python.exe`) on a synthetic ~45-doc local fixture probe (`score=5.41..8.91`) directly reproduces why the **4/10 logged Colab Stage-3 collisions** (`ORIGINAL_REQUEST.md:21`, `docs/EXPERIMENT_LOG.md:20`)—plus a **5th verified retriever vulnerability** on the dark-closet prompt—occur:

1. **`"Explain the water cycle."` -> Plant Nutrients *(logged Stage-3 collision, 4/10)*:**
   - `_tokenize_terms("Explain the water cycle.")` returns **`['water', 'cycle']`** (only **2** terms because `explain` and `the` are stopwords).
   - Because `cmd_evaluate` sets `min_matched_terms=2` and has **no `min_score`**, *any* passage containing both `"water"` and `"cycle"` passes. Because BM25 is pure bag-of-words (no `"water cycle"` phrase boost) and `fineweb-edu` is unindexed (`max_docs=25_000`), an agricultural/botany Cosmopedia opening paragraph discussing `"water"` and `"nutrient cycle"` / `"plant life cycle"` wins on high TF of `water`/`cycle` (reproduced on our synthetic ~45-doc local fixture probe at `score=6.8442, matched_terms=2`). Notice this prompt wouldn't even pass training's `min_matched_terms=3`!
2. **`"Why does ice float on liquid water?"` -> Mars Watercourses *(logged Stage-3 collision, 4/10)*:**
   - `_tokenize_terms` returns **`['ice', 'float', 'liquid', 'water']`** (4 terms).
   - `min_matched_terms=2` permits matching **`['ice', 'water']` or `['liquid', 'water', 'ice']` without `"float"` or `"density"`**. In `openstax` Astronomy / planetary science, opening paragraphs on **Mars watercourses** densely repeat `"ice"`, `"liquid"`, and `"water"` (`score=8.9147, matched_terms=3` on our synthetic ~45-doc local fixture probe—clearing even the `8.0` training threshold!). Without stemming, `"float"` also fails to match `"floats"` or `"floating"`.
3. **`"Explain the difference between RAM and storage."` -> Capacitor Energy Storage *(logged Stage-3 collision, 4/10)*:**
   - `_tokenize_terms` returns **`['difference', 'between', 'ram', 'storage']`**.
   - Neither `"difference"` nor `"between"` is in `_STOPWORDS` (`nexus/retrieval.py:12-50`). An `openstax` Physics/EE paragraph about **potential difference** and **capacitor energy storage** between plates matches **3 of 4 query terms** (`difference`, `between`, `storage`) with **zero occurrences of `ram`** (`score=8.3325, matched_terms=3` on our synthetic ~45-doc local fixture probe)! Meanwhile, `fineweb-edu` CS articles explaining RAM vs. SSD/HDD storage sit past line `28,500` and are never indexed.
4. **`"Solve for x: 2x + 5 = 15."` -> Quadratic Formula *(logged Stage-3 collision, 4/10)*:**
   - `_tokenize_terms` returns **`['solve', '2x', '15']`** because `len(t) > 1` **strips `'x'` and `'5'`**, leaving only 3 tokens.
   - `min_matched_terms=2` allows matching just **`'solve'` + `'15'`** inside `auto_math_text` (lines `~21k..25k`, present in eval's `max_docs=25_000` despite being absent from train's `max_docs=15_000`!). Any quadratic-equation opening paragraph saying *"solve ... = 15"* (`score=7.00, matched_terms=2` on our synthetic ~45-doc local fixture probe) wins BM25. Furthermore, math equations should never use text RAG in the first place.
5. **`"Why does a plant die if placed in a dark closet for weeks?"` -> Plant Growth / Regression *(synthetic ~45-doc local fixture vulnerability, not a logged Colab Stage-3 output)*:**
   - `_tokenize_terms` returns **`['plant', 'die', 'placed', 'dark', 'closet', 'weeks']`**.
   - Matching just generic **`'plant'` + `'weeks'`** (`min_matched_terms=2`, `score=5.4096` on our synthetic ~45-doc local fixture probe) illustrates how an `openstax` Introductory Statistics opening paragraph modeling **plant growth over weeks with linear regression** can pass the unthresholded eval filter while ignoring `"dark"`, `"closet"`, and `"die"` completely. (Similarly, `"If a car travels 60 km per hour for 2.5 hours, how far does it go?"` loses `"2.5"` completely because `re.findall(r"[a-z0-9]+")` splits `"2.5"` into `"2"` and `"5"`, both dropped by `len(t) > 1`!)

---

## 4. Detailed Findings (Mandatory 9-Field Schema)

### RC-1 — Unverified Grounding in `build_sft_corpus` (`grounded=1997`) Pairs Independent Answers with Off-Topic Contexts
- **Finding:** `build_sft_corpus` attaches BM25 top-1 passages to `1,997` SmolTalk questions while retaining the original context-unaware `smol-magpie-ultra` answer, without relevance, overlap, or negative-abstention checks.
- **Severity:** **Critical**
- **Evidence:** `nexus/data/sft.py:251-265` (`retriever.query(q_key, top_k=1, min_matched_terms=3)`, `hits[0].score >= 8.0`, replacing `prompt` with `format_sft_prompt(q_key, context=hits[0].text)` while leaving `response` unchanged from `extract_qa_pair` at lines `109-115`); `experiments/logs/nexus_20m_stem_sft_v3_report.json:20` (`grounded=1997` out of `~2,400` triggered `smoltalk` rows = `83.2%` pass rate).
- **Observed behavior:** Any SmolTalk question (up to 380 chars) that shares 3 non-stopword terms and scores `>= 8.0` against the first `15,000` Stage-1 train docs receives a `Context:` prefix, while its target `response` still reflects the ungrounded SmolTalk reply.
- **Why it matters:** Training a `14.20M`-core Transformer on contradictory `(off-topic Context, closed-book Response)` and `(tangential Context, ungrounded Response)` pairs teaches neither reliable context extraction nor reliable context ignoring, corrupting Mode B conditioning.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Replace heuristic BM25 attachment over raw SmolTalk with a **curated, answer-verified grounded subset**: (1) construct/curate extractive or context-conditioned Q&A pairs where the answer is demonstrably supported by `Context:` (e.g., high lexical/entity recall between `Context:` and `response`, plus high query coverage `matched_terms / len(q_terms)`), (2) never attach retrieval to pure math/arithmetic prompts, and (3) either keep retrieval strictly deterministic/high-precision at inference or include a small controlled set of explicit distractor/abstention examples if the model must handle noisy contexts.
- **Expected impact:** Eliminates contradictory gradient signals during SFT and aligns `Context:` conditioning with faithful reading comprehension.
- **Verification test:** Add a unit/build check in `tests/test_sft_pipeline.py` verifying grounded examples meet minimum query-coverage and context-answer token overlap thresholds, and audit a random sample of 50 grounded pairs in the rebuilt dataset for `>=90%` topical/factual support.

---

### RC-2 — Inference-Time Retrieval Has Zero `min_score` Threshold (`min_score=0.0`) and Relaxes `min_matched_terms` to `2`
- **Finding:** `BM25PassageRetriever.query` implements no `min_score` or query-coverage threshold, and `cmd_evaluate` queries with `min_matched_terms=2` (weaker than training's `3` and `score >= 8.0`), blindly attaching irrelevant top-1 passages.
- **Severity:** **Critical**
- **Evidence:** `nexus/retrieval.py:142-179` (`BM25PassageRetriever.query` filters only `hits[doc_id] >= min_matched_terms`, default `2`, with no `min_score` or `min_coverage` parameter); `scripts/run_training.py:360-361` (`hits = retriever.query(qp, top_k=1, min_matched_terms=2); ctx = hits[0].text if hits else None`) vs. `nexus/data/sft.py:256-257` (`min_matched_terms=3`, `score >= 8.0`); `ORIGINAL_REQUEST.md:21` & `docs/EXPERIMENT_LOG.md:20` (4/10 logged Stage-3 collisions); synthetic ~45-doc local fixture probe reproducing off-topic matches at `score=5.41..8.91` (including the 4 logged collision patterns plus the 5th plant-growth-regression vulnerability).
- **Observed behavior:** Whenever a prompt shares >=2 generic non-stopword tokens with *any* indexed paragraph, `cmd_evaluate` attaches the top-1 passage regardless of how low the score or query coverage is—turning closed-book prompts into poisoned `Context:` prompts.
- **Why it matters:** A `17.47M` model performs markedly better closed-book (or abstaining from retrieval) than when fed an off-topic `Context:` that drags attention into unrelated Stage-1 domains (Mars, capacitors, regression, quadratic equations).
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Add normalized/calibrated gating to `BM25PassageRetriever.query`: (1) enforce `min_score` (calibrated per corpus or via BM25 query-normalized ratio `score / max_theoretical_query_score >= tau`), (2) enforce minimum query-term coverage (`matched_terms / len(q_terms) >= 0.5`, and `>= 2` only when `len(q_terms) <= 3` with high normalized score), and (3) align training and evaluation retrieval gates identically, falling back to `ctx = None` (`Question: ...\nAnswer:`) when confidence is below threshold.
- **Expected impact:** Prevents low-confidence off-topic passages (e.g., plant regression at `2/6` matched terms, Mars at missing `"float"`, capacitor at missing `"ram"`) from being injected at inference time.
- **Verification test:** Unit test in `tests/test_retrieval.py` verifying off-topic distractors (Mars/water, capacitor/storage, regression/plant) return `[]` under calibrated `min_score` + `min_coverage`, while true on-topic passages return `top_k=1`.

---

### RC-3 — `BM25PassageRetriever.from_jsonl` Truncates the Corpus Sequentially (`15k`/`25k` Docs) and Indexes Only `[:2]` Opening Paragraphs
- **Finding:** `from_jsonl` reads only the first `15,000` (train) / `25,000` (eval) sequential rows of Stage-1 `train.jsonl`—completely excluding `fineweb-edu` (`~23.5k` docs)—and indexes only the first 2 paragraphs (`[:2]`), missing actual definitions while indexing narrative Cosmopedia intros.
- **Severity:** **Critical**
- **Evidence:** `nexus/retrieval.py:118-140` (`max_docs: int = 25_000`, `for idx, line in enumerate(f): if idx >= max_docs: break`, `for para in txt.split("\n\n")[:2]`); `nexus/data/sft.py:193` (`max_docs=15_000`); `scripts/run_training.py:357` (`max_docs=25_000`); `notebooks/nexus_colab_training.ipynb:812-813` (`--retrieval-jsonl .../stem_v3_main_data/splits/train.jsonl`); `nexus/data/source.py:267-272` & `scripts/validate_dataset.py:157` (`stream_sources_sequentially` writes `10k openstax -> 12k khanacademy -> 8k auto_math_text -> 25k fineweb-edu`).
- **Observed behavior:** Training retrieval sees only ~9.5k `openstax` + ~5.5k `khanacademy` (0% `auto_math_text`, 0% `fineweb-edu`). Eval retrieval sees ~9.5k `openstax` + ~11.4k `khanacademy` + ~4.1k `auto_math_text` (still **0% `fineweb-edu`**). Definitions located in paragraph `3+` are never indexed, while Cosmopedia storytelling/problem-setup paragraphs `0..1` dominate the index.
- **Why it matters:** Explains both why encyclopedic definitions (water cycle, ice density, RAM vs. storage) are missing from the index and why train (`15k`) vs. eval (`25k`) index different source distributions (`auto_math_text` only in eval, triggering the `2x + 5 = 15 -> quadratic formula` collision).
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Build a **curated, dedicated STEM reference passage corpus** (separate from raw Stage-1 sequential `train.jsonl`), chunking full documents across all sections (`sliding/paragraph chunks` of ~300–650 chars snapped to sentences) and indexing concise encyclopedic/textbook definitions across **all** sources (including `fineweb-edu` `score >= 3.5` and curated STEM summaries) without sequential `max_docs` truncation.
- **Expected impact:** Dramatically increases recall of true domain definitions (water cycle, ice hydrogen-bond density, RAM vs. persistent storage, binary search, plant photosynthesis) and eliminates train/eval index skew.
- **Verification test:** Assert in an index-audit script / test that all corpus sources (`openstax`, `khanacademy`, `fineweb-edu`, or curated STEM KB) are represented in the built index and that a benchmark of 20 core STEM questions achieves `>= 85%` Recall@1 on the curated corpus.

---

### RC-4 — Destructive Query Tokenization (`len > 1`), Missing Stemming/Phrases, and Incomplete Stopwords
- **Finding:** `_tokenize_terms` discards all 1-character tokens (`x`, `5`, `2.5` -> `[]`), performs no stemming or bigram/phrase matching, and leaves high-frequency question-framing words (`difference`, `between`, `solve`, `find`, `work`, `weeks`) out of `_STOPWORDS`.
- **Severity:** **High**
- **Evidence:** `nexus/retrieval.py:11-55` (`_TOKEN_RE = re.compile(r"[a-z0-9]+")`, `if len(t) > 1 and t not in _STOPWORDS`); local probe output (`'Solve for x: 2x + 5 = 15.' -> ['solve', '2x', '15']`; `'Explain the difference between RAM and storage.' -> ['difference', 'between', 'ram', 'storage']`; `'If a car travels 60 km per hour for 2.5 hours, how far does it go?' -> ['car', 'travels', '60', 'km', 'per', 'hour', 'hours', 'far', 'go']`).
- **Observed behavior:** Mathematical symbols and decimal numbers are silently stripped or mangled; singular/plural variants (`hour`/`hours`, `float`/`floats`, `plant`/`plants`, `cycle`/`cycles`) fail to match; multi-word concepts (`"water cycle"`, `"binary search"`, `"quadratic formula"`) receive zero phrase bonus; and generic framing tokens (`difference`, `between`, `solve`, `weeks`) trigger false 2-term matches.
- **Why it matters:** Directly causes `RAM vs storage -> capacitor` (`difference` + `between` + `storage`), `2x + 5 = 15 -> quadratic` (`solve` + `15`), `water cycle -> plant nutrients` (no phrase requirement), and `ice float` missing `"floats"`/`"floating"`.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** (1) Expand `_STOPWORDS` with question-framing/function words (`between`, `difference`, `role`, `work`, `find`, `solve`, `far`, `go`, `per`, `placed`, `using`, `explain`, `describe`, `compare`, `calculate`); (2) add lightweight suffix stemming (or Porter/Snowball-lite stemmer in pure Python) plus character-2-gram/bigram phrase boosting for adjacent non-stopword query pairs (`"water_cycle"`, `"binary_search"`, `"ice_float"`); (3) preserve numeric/decimal tokens (`\d+(?:\.\d+)?`) while routing pure math/arithmetic queries away from text retrieval altogether.
- **Expected impact:** Cuts spurious keyword-only collisions while boosting precision on multi-word STEM entities and morphological variants.
- **Verification test:** Unit tests in `tests/test_retrieval.py` verifying bigram/stemming sensitivity (`"floating"` matches `"float"`, `"water cycle"` ranks above scattered `"water" ... "cycle"`) and math/decimal preservation without false `difference`/`between` collisions.

---

### RC-5 — Training-Inference Conditioning Conflict on `Context:` in a `14.20M`-Core Model
- **Finding:** Mixing `~10%` unverified `(Context, Response)` pairs (`targets` masked on `Context:`) with `~90%` ungrounded/replay examples on a `17.47M` model initialized from Stage-1 causes `Context:` keywords to hijack generation toward Stage-1 prose or loops whenever retrieved context is off-topic.
- **Severity:** **High**
- **Evidence:** `nexus/data/sft.py:251-277, 451-452` (`~1,897` grounded train rows = `9.9%` of `19,122`, with `Context:` tokens masked as `-100`); `nexus/model/transformer.py` + `configs/model_nexus_20m.yaml` (`14.20M` core Transformer params, trained `294.9M` tokens on Stage-1 Cosmopedia/FineWeb-Edu continuation); `ORIGINAL_REQUEST.md:21` & `docs/EXPERIMENT_LOG.md:20` (accurate DNA completion with `repeat_4gram=0.0273` when `Context:` is on-topic vs. capacitor/Mars/quadratic/plant-nutrient drift on the 4/10 logged off-topic passages).
- **Observed behavior:** When `Context:` is on-topic, it anchors entity vocabulary and helps the small model answer accurately; when `Context:` is off-topic, the model lacks any learned gating mechanism to reject `Context:` and instead hallucinates/borrows from `Context:` keywords or falls into repetition loops.
- **Why it matters:** A `17.47M` model cannot reliably perform implicit NLI filtering over arbitrary noisy contexts unless explicitly trained with clean extractive examples *or* protected by a high-precision retriever that refuses to inject low-confidence context.
- **Root cause confidence:** **Likely** (the exact fraction of noisy vs. clean pairs in the `1,997` Drive rows requires inspecting `sft_train.jsonl` on Drive, though the structural code mechanism and contrasting Stage-3 qualitative outcomes are confirmed).
- **Recommended fix:** Treat RAG for `17.47M` as a **two-stage high-precision contract**: (1) keep retrieval gating strict (`RC-2`) so off-topic contexts are never passed to the small model (defaulting cleanly to `Mode A`), (2) train `Mode B` strictly on clean context-supported Q&A pairs (`RC-1`), and (3) optionally include ~5–10% explicit distractor examples if abstention/fallback to `Question:` is desired, rather than silently contradicting `Context:` during training.
- **Expected impact:** Preserves the strong accuracy gain seen on on-topic grounded queries (like DNA) while eliminating context-induced hallucination on out-of-coverage queries.
- **Verification test:** Compare `Mode B` accuracy on (a) curated gold-context prompts, (b) noisy-context prompts, and (c) thresholded end-to-end RAG prompts vs. `Mode A` closed-book baseline.

---

### RC-6 — Conflated Mode A / Mode B Metrics in Validation (`sft_val.jsonl`) and Evaluation (`cmd_evaluate`)
- **Finding:** Grounded (`Mode B`) and closed-book (`Mode A`) SmolTalk examples share `"source": "smoltalk"` in `sft_val.jsonl`, and `cmd_evaluate` evaluates `grounded_qa_samples` without logging retrieval scores, matched terms, hit/abstain decisions, or oracle-context reader accuracy.
- **Severity:** **High**
- **Evidence:** `nexus/data/sft.py:276` (`{"prompt": prompt, "response": response, "source": kind}` writes `"smoltalk"` for both grounded and ungrounded rows); `nexus/evaluation/evaluate.py:113-137` (`evaluate_sft_sources` groups only by `row["source"]`); `scripts/run_training.py:354-376` (`grounded_qa_samples` omits `hits[0].score`, `hits[0].matched_terms`, `ctx is not None`, and never evaluates with gold/oracle contexts).
- **Observed behavior:** Validation loss (`smoltalk val_loss=1.4761`) blends closed-book Q&A and context-assisted Q&A, while `grounded_qa_samples` conflates retriever failures (4/10 logged off-topic passages in Stage-3) with reader/generator failures.
- **Why it matters:** Without separating Mode A vs. Mode B validation and decoupling Retriever Recall@1/Precision from Reader Grounded Faithfulness, developers cannot tell whether a grounded failure is caused by BM25 or by the Transformer.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** (1) Tag grounded rows with `"source": "smoltalk_grounded"` (or a `"grounded": true` field used by `evaluate_sft_sources`) so Mode A and Mode B `val_loss` are tracked separately; (2) evaluate Mode A (closed-book) and Mode B (context-assisted) as distinct benchmark suites; (3) inside Mode B evaluation, report **three** separate metrics: (a) **Retriever Quality** (Recall@1, Precision@1, abstain rate on negative queries), (b) **Oracle-Context Reader Quality** (model given gold `Context:`), and (c) **End-to-End RAG Quality** (logging `retrieval_score`, `matched_terms`, `context_used: bool`, `eos_rate`, and `repeat_4gram`).
- **Expected impact:** Provides clean diagnostic separation between retrieval quality and `17.47M` language model grounding fidelity.
- **Verification test:** Unit test in `tests/test_sft_pipeline.py` verifying `evaluate_sft_sources` reports separate keys for grounded vs. ungrounded Q&A and `cmd_evaluate` emits `retrieval_score` and `matched_terms` in `grounded_qa_samples`.

---

### RC-7 — `snap_to_sentence_limit` Drops Long-First-Sentence Passages, Index Lacks Passage Deduplication, and `512`-Cap Biases Grounded Training Length
- **Finding:** `snap_to_sentence_limit` returns `""` when the first sentence exceeds `750` chars, `BM25PassageRetriever` indexes duplicate/boilerplate paragraphs without dedup, and `build_sft_corpus` silently drops grounding when `Context + Q + A > 513` tokens.
- **Severity:** **Medium**
- **Evidence:** `nexus/retrieval.py:57-68, 97-109` (`snap_to_sentence_limit` returns `""` if `last_end < 120`, verified by local probe returning `''`; no `ExactDeduplicator` over `snapped` passages); `nexus/data/sft.py:259-264` (falls back to ungrounded `prompt` if `candidate_prompt + response + 1 > 513`, biasing grounded training examples toward short responses).
- **Observed behavior:** Multi-clause mathematical/scientific opening sentences `>750` chars are silently discarded (`len(snapped) < 80`); repeated Cosmopedia boilerplate intros skew `df`/`idf`; and grounded training examples skew shorter than ungrounded SmolTalk examples.
- **Why it matters:** Reduces index coverage on dense STEM derivations, distorts BM25 IDF weights, and restricts Mode B training exposure to short-form answers only.
- **Root cause confidence:** **Confirmed**
- **Recommended fix:** Deduplicate passages by normalized digest inside `BM25PassageRetriever.__init__`; add a clean word-boundary fallback (`<= max_chars` when no sentence punctuation exists before 750 chars, or smaller chunk size `~450–550` chars with sentence-window chunking) to preserve `512`-token headroom for longer grounded answers.
- **Expected impact:** Recovers dropped STEM passages, stabilizes IDF scoring, and increases token budget available for grounded answers inside `context_length=512`.
- **Verification test:** Unit test in `tests/test_retrieval.py` verifying deduplication of identical passages and graceful word-boundary fallback on long single-sentence passages, plus `build_sft_corpus` logging `grounded_overlong_fallback` count.

---

## 5. Answers to Mandatory Questions (Q5, Q6, Q8 & Grounding Scope)

*(Note: `ORIGINAL_REQUEST.md` summarizes Mandatory Technical Questions 1–12 by topic without reproducing verbatim numbered question text; below are direct, code-verified answers addressing the Retrieval/Grounding, Training-Inference `Context:` Interaction, and Evaluation Separation questions—specifically Q5, Q6, Q8.)*

### Q5 — Why did Stage-3 grounded examples retrieve irrelevant contexts, and is the defect in training data creation, inference retrieval, or both?
**Both.** At **training data creation** (`nexus/data/sft.py:193, 251-265`), `build_sft_corpus` indexes only the first `15,000` sequential Stage-1 `train.jsonl` docs (`0% auto_math_text`, `0% fineweb-edu`), only `[:2]` opening paragraphs, and attaches top-1 BM25 hits (`min_matched_terms=3, score >= 8.0`) to `1,997` SmolTalk examples while keeping the **context-unaware Magpie-Ultra answer** with zero relevance or overlap check. At **inference time** (`scripts/run_training.py:357-361`, `nexus/retrieval.py:11-55, 118-179`), `cmd_evaluate` indexes only `25,000` sequential docs (still **`0% fineweb-edu`**), drops single-character tokens (`x`, `5`, `2.5`), lacks stemming/bigrams and key stopwords (`difference`, `between`, `solve`, `weeks`), and queries with `min_matched_terms=2` and **no `min_score` threshold (`min_score=0.0`)**—guaranteeing off-topic attachments whenever 2 generic words collide. This directly explains the **4/10** Stage-3 collisions explicitly logged in `ORIGINAL_REQUEST.md:21` and `docs/EXPERIMENT_LOG.md:20` (`water + cycle` -> plant nutrients; `ice + water` -> Mars watercourses; `difference + between + storage` -> capacitor energy storage; `solve + 15` -> quadratic formula), while our synthetic ~45-doc local fixture probe (`score=5.41..8.91`) additionally demonstrates the same vulnerability for a 5th case (`plant + weeks` -> plant growth regression on the dark-closet prompt).

### Q6 — What does training on the `1,997` grounded examples teach a `17.47M` model about `Context:`, and how do Mode A and Mode B interact at inference?
Training a `14.20M`-core Transformer (initialized from `294.9M` tokens of Stage-1 prose continuation) on `~1,897` noisy `(Context, Response)` pairs—where `Context:` is masked (`-100`), looks stylistically identical to Stage-1 Cosmopedia text, and frequently disagrees with or is ignored by the independent SmolTalk `Response`—produces an **unstable dual regime**:
- The model does **not** learn reliable context-relevance gating or abstention (there are zero explicit "ignore irrelevant context" training examples, and `14.20M` core parameters lack spare capacity for implicit NLI).
- Instead, `Context:` acts as a **strong topical prime**: when BM25 lands on-topic (e.g., DNA in cells, `repeat_4gram=0.0273`, EOS-stopped), `Context:` supplies the exact domain entities the `17.47M` weights cannot memorize reliably; when BM25 lands off-topic (plant nutrients, Mars watercourses, capacitor energy storage, quadratic formula), surface keywords in `Context:` **hijack** attention into the wrong domain, causing keyword hallucination, semantic drift, or repetition loops.

### Q8 — Should grounded (context-assisted) examples be evaluated separately from closed-book Q&A?
**Yes—strictly separately, and with retriever vs. reader decoupling:**
1. **Separate Mode A (Closed-Book `Question: ...\nAnswer:`) from Mode B (Context-Assisted `Context: ...\nQuestion: ...\nAnswer:`)** in both `sft_val.jsonl` (`evaluate_sft_sources` must split `"smoltalk_grounded"` vs. `"smoltalk_ungrounded"`) and generative benchmarks, because Mode A tests parametric recall/reasoning while Mode B tests grounded reading comprehension.
2. **Decouple Retriever Quality from Generator Quality inside Mode B:** Do not rely solely on `grounded_qa_samples` mixing unverified BM25 outputs with LLM generation. Report **(a)** Retriever Recall@1 / Precision@1 / abstain rate on a labeled corpus, **(b)** Oracle-Context Reader accuracy (passing curated gold `Context:` to measure faithfulness/EOS/looping), and **(c)** End-to-End RAG accuracy with logged `retrieval_score`, `matched_terms`, and `context_attached` flags.
3. **Exclude pure arithmetic/symbolic math (`2x + 5 = 15`, `60 km/h * 2.5 h`) from text RAG** altogether—text passage retrieval actively harms algebraic/numeric prompts when equations collide with unrelated math prose.
