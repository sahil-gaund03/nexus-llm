# NEXUS-LLM — Model Quality Audit & Improvement Plan

**Date:** 06 December 2026
**Audited Baseline:** `NEXUS-5M v2` (`nexus-5m-main-v2`, commit `05427bd`, `5,273,088` unique parameters)
**Status:** Investigation complete. **No model weights, checkpoints, or training pipelines were modified during this audit.**

---

## Executive Summary

`NEXUS-5M v2` achieved a **>2.1× perplexity improvement** over `NEXUS-5M v1` (`val_loss` `4.3015 → 3.5279`, `perplexity` `73.81 → 34.05`), proving that the PyTorch architecture, causal mask, training loop, and checkpoint/resume mechanics work correctly.

However, **an honest diagnosis confirms `NEXUS-5M v2` cannot reliably answer educational prompts accurately.** Live inspection of raw streamed documents and code revealed **two distinct root causes**:
1. **Severe dataset contamination in `edu-mix`:** Unfiltered `Simple Wikipedia` entity articles (`"is the most popular metal band..."`), `Cosmopedia openstax` records with `audience='young_children'` (`23%` of sampled rows — generating bedtime stories like *"Jobs the Turtle"*), sequentially biased elementary `khanacademy` counting lessons, and web navigation boilerplate in `FineWeb-Edu`.
2. **Hard model capacity & capability ceiling:** `NEXUS-5M` has only **`3,159,040` core Transformer block parameters** (`40.1%` of its `5.27M` weights sit in the embedding table), and base next-token pretraining alone does not produce factual Q&A behavior.

Even scaling to **`NEXUS-20M` (`17.47M` params)** on a clean STEM corpus requires realistic multi-session Colab compute (~300M–350M tokens) plus a **separate Stage-2 educational Q&A fine-tuning stage** (and optionally grounded retrieval over trusted STEM passages) to reliably answer educational questions without hallucinating.

---

## 1. Identified Problems & Empirical Evidence (Phases 1–3)

### Phase 1 — Dataset & Tokenizer Diagnosis (Live Streamed Probes)

We ran read-only streaming inspections across every source used in `edu-mix` (`nexus/data/source.py`) and candidate `Cosmopedia auto_math_text`:

| Source & Config | Sampled | Avg / Min / Max Chars | STEM Keywords in First 600 Chars | Observed Problems (Direct Evidence) |
| :--- | :---: | :---: | :---: | :--- |
| `wikimedia/wikipedia` (`20231101.simple`) | 100 | 4,374 / 71 / 25,827 | `30 / 100` (30%) | Alphabetically ordered start (`April`, `August`, `Art`); `6/100` under 200 chars (`min=71`); heavy pop-culture/band/biography template dominance (`"X is the most popular..."`). |
| `HuggingFaceTB/cosmopedia` (`openstax`) | 60 (meta: 200) | 4,161 / 708 / 9,926 | `18 / 60` (30%) | **`46 / 200` (23%)** have `audience='young_children'`, generating fictional animal stories (*"Title: A Fun Adventure with Jobs the Turtle!"*); mixed non-STEM sociology/economics. |
| `HuggingFaceTB/cosmopedia` (`khanacademy`) | 60 (meta: 200) | 2,855 / 439 / 9,630 | `9 / 60` (15%) | `100%` `format='textbook_narrative_tone'`, `audience='general'`; unshuffled prefix starts sequentially at kindergarten counting (*"counting objects"*, *"number grid"*). |
| `HuggingFaceTB/cosmopedia` (`auto_math_text`) | 60 (meta: 200) | 2,771 / 567 / 11,480 | **`29 / 60` (48%)** | `100%` `format='educational_piece'` (`grade_school_students` + `college_students`); **excluded** from `v2`. |
| `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `score >= 3.5`) | 60 (of 370 scanned) | 4,501 / 653 / 15,232 | `15 / 60` (25%) | Only `15.2%` (`76/500`) pass `score >= 3.5`; web boilerplate (`"Network With Us Join us on Facebook..."` at `score=3.5625`) and non-STEM history (`King James II`) still pass. |

**Tokenizer Assessment (`tokenizer/train_tokenizer.py`):**
- Uses Hugging Face `tokenizers` `ByteLevel` BPE (`vocab_size=8000`, `add_prefix_space=False`) trained strictly on the training split (`0` train/val leakage verified).
- **Strength:** Byte-level alphabet (`256` bytes + `4` special tokens) guarantees UTF-8/Unicode/math symbol round-trip without `<unk>` crashes (`tests/test_tokenizer.py` passes).
- **Limitation:** At `8,000` vocab on a multi-domain corpus (`45.96M` tokens), multi-syllable STEM terms (`photosynthesis`, `electromagnetic`, `algorithm`) split into multiple subwords, consuming more of the `256`-token context window.

---

### Phase 2 — Model & Training Pipeline Audit (Bugs vs. Limitations)

We audited `nexus/model/*`, `nexus/data/*`, `nexus/training/*`, `nexus/evaluation/*`, and `nexus_5m_main_v2_report.json`:

#### Verified Correct (No Core Math or Training-Loop Bugs)
- **Parameter count (`nexus/model/transformer.py`):** Exact measured unique count is **`5,273,088`** (`embeddings: 2,113,536`, `blocks: 3,159,040`, `ln_final: 512`, weight-tied `lm_head`).
- **Causal masking (`nexus/model/attention.py`):** Explicit lower-triangular boolean buffer `tril` masks `j > i` to `-inf` before softmax; unit tests (`tests/test_causal_mask.py`) prove identically zero future-to-past logit and gradient leakage.
- **Label shifting & loss (`nexus/data/dataset.py`, `nexus/model/transformer.py`):** `ShardedTokenDataset` slices `context_length + 1` tokens into `(tensor[:-1], tensor[1:])`; `F.cross_entropy` evaluates natural-log token NLL accurately (`ignore_index=-100`, no `PAD` tokens in dense shards).
- **Split & leakage (`nexus/data/shard.py`, `nexus/data/deduplicate.py`):** Deterministic keyed SHA-256 split before tokenizer training; `0` exact overlap enforced on both `main` and `main_v2`.
- **Optimizer, schedule, & resume (`optimizer.py`, `scheduler.py`, `checkpoint.py`, `train.py`):** Decoupled AdamW (no decay on biases/LayerNorm), warmup + cosine decay, and atomic checkpointing (`latest.pt`, `best_val.pt`) all verified; `main_v2` resumed cleanly on Colab T4 to step `10,000`.
- **Convergence curve (`main_v2`):** Validation loss decreased monotonically from `5.3563` (step 500) to `3.5279` (step 10,000). Crucially, steps `8,500 → 10,000` improved by only `0.0206` (`3.5485 → 3.5279`), confirming **5M capacity saturation**, not an optimization failure.

---

### 2. Bugs vs. Data / Model Limitations

| Finding | Classification | Exact Location / Evidence | Impact |
| :--- | :--- | :--- | :--- |
| **`Simple Wikipedia` entity bias & `Cosmopedia` `young_children` stories** | **Data Curation Defect** | `nexus/data/source.py` (`default_edu_mix_specs`); `46/200` `openstax` rows are `young_children`; `Simple Wikipedia` entity leads | **High** — directly caused `"Photosynthesis is the most popular metal band..."` and `"The main character has a computer network..."` |
| **Unshuffled sequential streaming prefix** | **Data Sampling Defect** | `nexus/data/source.py` (`stream_huggingface_dataset`) | **Medium-High** — biased `khanacademy` toward elementary counting and `Simple Wikipedia` toward alphabetical `A*` entries |
| **No web-boilerplate or near-duplicate filter** | **Data Cleaning Gap** | `nexus/data/clean.py`, `nexus/data/deduplicate.py` | **Medium** — allows social/nav snippets (`"Join us on Facebook..."`) inside `FineWeb-Edu >= 3.5` |
| **Empty-prompt `fallback_start_id=2` (`<|bos|>`) never seen in training** | **Minor Code Bug** | `nexus/evaluation/generate.py:56` vs `nexus/data/shard.py:154` (only appends `<|eos|>=3`) | **Low** — affects empty prompts only (not non-empty evaluation prompts) |
| **Cross-document packing without attention boundary reset** | **Architectural Simplification** | `nexus/data/shard.py:154`, `nexus/data/dataset.py` | **Low-Medium** — tokens after `<|eos|>` can attend to the tail of the prior unrelated document within the 256-token window |
| **`bfloat16` autocast selected on Turing `Tesla T4`** | **Suboptimal Hardware Selection** | `nexus/training/train.py:44` (`torch.bfloat16` logged in `run_metadata.json`) | **Low** — numerically stable, but Turing `sm_75` lacks native bf16 Tensor Cores (`fp16` + `GradScaler` can be faster) |
| **Batch-skipping on resume with `shuffle=True`** | **Minor Resume Imprecision** | `nexus/training/train.py:122-125` + `scripts/run_training.py:73` | **Negligible** — skips into a fresh shuffled order rather than exact deterministic replay when `shuffle=True` |
| **`3.16M` core Transformer params** | **Model Capacity Limit** | `configs/model_nexus_5m.yaml` (`5,273,088` total, `2,113,536` embeddings) | **Critical** — physically insufficient to memorize broad factual STEM definitions |
| **Base next-token pretraining only (no Q&A SFT / retrieval)** | **Training Objective Gap** | `nexus/training/train.py` | **Critical** — learns document continuation rather than question answering or abstention |

---

### Phase 3 — `NEXUS-5M v2` Baseline Evaluation

**Checkpoint:** `main_v2_run/checkpoints/best_val.pt` (Step `10,000`, stored on Google Drive — not present locally on Windows).
**Aggregate Validation Metrics (`2,357,504` tokens):**
- **Validation Cross-Entropy (natural log):** `3.5279`
- **Validation Perplexity (`exp(val_loss)` on `v2` 8k BPE):** `34.05` *(Note: Perplexity measures next-token prediction fluency on this specific tokenization and validation split; it does **not** measure factual accuracy.)*

**Qualitative Rubric on Recorded Baseline Outputs (`temp=0.6`, `top_k=25`, `rep_penalty=1.15`, `seed=42`):**

| Prompt | Category | Repetition (0–2) | Relevance (0–2) | Factual Correctness (0–2) | Observed Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `"Photosynthesis is"` | Definition | 2 (clean) | 0 (unrelated) | 0 (false) | Wikipedia template hallucination (*"most popular metal band"*) |
| `"A computer network is"` | CS | 1 (mild) | 1 (partial) | 0 (inaccurate) | Mixed story framing (*"The main character has a computer network..."*) |
| `"The water cycle"` | Science | 2 (clean) | 1 (partial) | 0 (inaccurate) | Vague/incorrect (*"stored in the air... three different types of water"*) |
| `"In mathematics, a prime number"` | Math | 2 (clean) | 1 (math style) | 0 (wrong def) | Confused prime number with factor/addition lesson (*"Example 1..."*) |
| `"A simple explanation of gravity:"` | Science | 2 (clean) | 1 (partial) | 0 (false formula) | Hallucinated equation (*"gravitational force (a particle) = π/2"*) |
| `"An algorithm is"` | CS | 0 (loop at end) | 1 (partial) | 0 (vague) | Degenerated into `"-two-one-tone-tone-tone-"` suffix loop |

*Short Reasoning Note:* Prompts for multi-step short reasoning (e.g., *"If a train travels 60 km in 1.5 hours..."* or *"Why does ice float on water?"*) were not included in the 6-prompt Colab report (`QUALITATIVE_PROMPTS`), and `best_val.pt` is on Google Drive. Expanding `QUALITATIVE_PROMPTS` to 12–15 prompts covering short reasoning is part of the proposed evaluation plan below.

---

## 4. Recommended Fixes, Ranked by Priority

1. **P0 — Curate a Pure STEM/Explanatory Corpus (Drop `Simple Wikipedia` & Filter `Cosmopedia`):**
   - **Remove `wikimedia/wikipedia` (`20231101.simple`)** completely to eliminate entity/band stub bias and `CC-BY-SA-3.0` ShareAlike complexity.
   - **Filter `HuggingFaceTB/cosmopedia`:** Drop `audience == 'young_children'` and story formats; select `auto_math_text` (`100%` `educational_piece`), `openstax` (`textbook_academic` / `scientific_article` / `e-learning_module` excluding `young_children`), and `khanacademy` (shuffled across shards, not just the first sequential rows!).
   - **Filter `FineWeb-Edu` (`sample-10BT`):** Require `score >= 3.5` (or `>= 3.7`), add boilerplate phrase/URL-nav stripping in `clean.py`, and optionally apply a lightweight STEM/explanatory topic filter (documented transparently in `DATA_CARD.md`).
   - **Shuffle / interleave across shard streams (`ds.shuffle(seed=42, buffer_size=10_000)`):** Prevents topic/alphabet ordering bias.
2. **P1 — Scale Architecture to `NEXUS-20M` (`17,465,088` params, `ctx=512`) After a Small Controlled Pilot:**
   - Expands core Transformer block parameters **4.5×** (`3.16M → 14.20M`), enabling real concept retention and longer `512`-token explanations.
3. **P2 — Add Stage-2 Educational Q&A Instruction Fine-Tuning (Separate From Pretraining):**
   - Fine-tune the converged `NEXUS-20M` base checkpoint on a clean, open-licensed educational Q&A / explanation dataset (strictly held out from evaluation prompts) using explicit `<|question|>` / `<|answer|>` (or `Question:` / `Answer:` + `<|eos|>`) formatting.
4. **P3 — Fix Minor Code Defects (`generate.py` & `train.py`):**
   - Align empty-prompt start token in `generate.py` with `<|eos|>` (or insert `<|bos|>` during sharding) so unseen ID `2` is never fed at inference.
   - Investigate `fp16` + `GradScaler` throughput vs `bfloat16` on `Tesla T4` during the controlled pilot.
   - Add min-document-length / boilerplate rules and near-duplicate hashing (e.g., MinHash or prefix+line dedup) in `clean.py` / `deduplicate.py`.
5. **P4 — Evaluate Grounded Local Retrieval (RAG) Over Curated STEM Passages (Optional Scope Extension):**
   - Even at `17.47M` parameters, a from-scratch model will still hallucinate niche facts (`π/2` gravity equations). Pairing `NEXUS-20M` (Stage-2 SFT) with a lightweight local BM25/TF-IDF index over verified public OpenStax/STEM snippets (zero external LLM APIs!) is the single most reliable way to ground answers factually.

---

## 5. `NEXUS-5M` vs. `NEXUS-20M` Comparison & Colab Feasibility

*(All `NEXUS-20M` runtime and VRAM figures are **estimates** to be measured in a controlled pilot before committing to a full run.)*

| Dimension | Option 1: Improved `NEXUS-5M` (Clean STEM) | Option 2: `NEXUS-20M` (`configs/model_nexus_20m.yaml`) |
| :--- | :--- | :--- |
| **Total / Core Block Params** | `5,273,088` / `3,159,040` | `17,465,088` / `14,195,712` (**4.5× core**) |
| **Layers / Heads / `d_model` / `ctx`** | `4` / `4` / `256` / `256` | `8` / `6` / `384` / `512` |
| **Chinchilla Target (~20 tok/param)** | ~105M tokens | **~350M tokens** (minimum ~180M–250M; ideal ~350M) |
| **Estimated T4 VRAM** | `~1.4 GiB` *(measured)* | **~4–7 GiB** *(est. at micro-batch 16, ctx 512)* |
| **Estimated T4 Throughput** | `~44k–54k tok/s` *(measured)* | **~14k–24k tok/s** *(est., ~3–4× slower than 5M)* |
| **Estimated T4 Time for Target Budget** | ~35–50 min (`105M–150M` tok) | **~4.0–7.0 hours** for `350M` tokens *(NOT feasible in 2–3 hours! Requires **2–4 resumable Colab sessions**)* |
| **Browser ONNX Asset Size** | `~21 MB` (`fp32`) / `~6 MB` (`int8`) *(est.)* | `~70 MB` (`fp32`) / `~18–22 MB` (`int8`) *(est.)* |
| **Expected Quality Ceiling** | Cleaner grammar, still high factual error rate on STEM definitions | Noticeably better coherence and concept retention, **still requires Stage-2 Q&A SFT (and ideally retrieval) for reliable factual Q&A** |

**Colab Feasibility Warning:** Do **not** assume `2–3 hours` is enough for `NEXUS-20M`. Free Colab sessions vary in duration and GPU quota can throttle mid-day. A realistic `NEXUS-20M` run (`~250M–350M` tokens) **must** be executed as **checkpoint-resumable 60–90 minute segments** saved to Google Drive (`checkpoint_interval: 250` or `500`), **only after** a 10-minute controlled `NEXUS-20M` pilot verifies exact `tok/s` and peak VRAM.

---

## 6. Proposed Controlled Experiments & Evaluation Plan (Phases 4–5)

### Experiment 1 (Controlled Pilot — Required First, ~15 min on Colab T4)
1. **Build Clean STEM-Only Corpus (`stem-v3` pilot, ~20M–30M tokens):**
   - `Cosmopedia`: `auto_math_text` + `openstax` (`audience != 'young_children'`) + `khanacademy` (stream-shuffled), plus `FineWeb-Edu` (`score >= 3.5` with boilerplate stripping). **Zero `Simple Wikipedia`.**
   - Inspect 30 random cleaned documents from `train.jsonl` and `val.jsonl` before training to verify STEM purity.
2. **Run Side-by-Side 1,000-Step Controlled Pilot (`NEXUS-5M` vs. `NEXUS-20M`):**
   - Measure exact `NEXUS-20M` `tokens/sec`, `peak_cuda_mb` (`fp16` vs `bf16`), and initial validation loss slope (`step 250, 500, 1000`).
   - Calculate exact hours required for `200M` vs `350M` tokens before committing to full training.

### Experiment 2 (Full `NEXUS-20M` STEM Pretraining — Gated on Pilot Approval)
- Scale `stem-v3` to ~`120M–180M` unique cleaned tokens (or ~`250M–350M` token steps across `1.5–2.0` epochs) in resumable Drive-backed sessions.

### Experiment 3 (Phase 5: Separate Stage-2 Educational Q&A Instruction Fine-Tuning)
- **Strict Separation:** Base pretraining checkpoint is frozen as `base_best_val.pt` and **never** mixed with SFT data.
- **SFT Dataset Gate:** Curate open-licensed Q&A/explanation pairs (e.g., derived from verified public STEM Q&A / OpenStax-style questions, checked for license and deduplicated against every prompt in the evaluation suite so `0` eval leakage occurs).
- **Formatting & Loss Masking:** Format as `Question: <prompt>\nAnswer: <response><|eos|>` and mask prompt tokens (`ignore_index=-100`) so cross-entropy trains only on the answer and EOS stop token.
- **Safety / Abstention:** Include clear short refusal examples for out-of-scope or ambiguous queries where grounded knowledge is absent.

### Expanded Evaluation Suite (15+ Fixed Prompts, Separate from Training/SFT)
Evaluate every stage (`NEXUS-5M v2` baseline vs. `NEXUS-20M` base vs. `NEXUS-20M` SFT) on:
- **Definitions (3):** `"Photosynthesis is"`, `"An algorithm is"`, `"A prime number is"`
- **Science Explanations (4):** `"Explain the water cycle."`, `"How does gravity affect falling objects?"`, `"Why does ice float on liquid water?"`, `"What is the role of DNA in cells?"`
- **Mathematics (3):** `"Explain how to find the greatest common divisor of 12 and 18."`, `"What is the Pythagorean theorem?"`, `"Solve for x: 2x + 5 = 15."`
- **Computer Science (3):** `"What is a computer network?"`, `"Explain the difference between RAM and storage."`, `"How does binary search work?"`
- **Short Reasoning (3):** `"If a car travels 60 km per hour for 2.5 hours, how far does it go?"`, `"Why does a plant die if placed in a dark closet for weeks?"`, `"Which is faster for searching a sorted list of 1,000 items: linear search or binary search, and why?"`

**Metrics Tracked Separately:** Held-out `val_loss`, natural-log `perplexity`, n-gram repetition rate (`distinct-2` / 3-gram repeat), topic relevance (0–2), and factual correctness (0–2, human-verified).

---

## 7. Risks & Mitigation

1. **Free Colab Quota / Session Timeouts:** A 350M-token `NEXUS-20M` run spans multiple sessions and may hit temporary free T4 rate limits. *Mitigation:* Save atomic Drive checkpoints every 250 steps and decide exact final token budget only after the 1,000-step pilot measurement.
2. **Synthetic Data Hallucinations (`Cosmopedia`):** `Mixtral-8x7B`-generated textbooks can themselves contain occasional factual mistakes. *Mitigation:* Spot-check samples and disclose provenance in `DATA_CARD.md`; consider adding grounded retrieval (P4) over verified OpenStax source text if strict factual accuracy is required.
3. **Browser Asset Size (`NEXUS-20M`):** `fp32` ONNX (~70 MB) can be slow to download and run in browser WASM. *Mitigation:* Test `int8` dynamic quantization (~18–22 MB estimate) with strict parity checks in Milestone 6.
4. **Scope Creep vs. Milestone Schedule:** Adding SFT and retrieval extends the original `NEXUS-5M` MVP plan ([09_MILESTONES_AND_TIME_ESTIMATE.txt](file:///d:/NEXUS-LLM/09_MILESTONES_AND_TIME_ESTIMATE.txt)).

---

## 8. Recommendation & Request for Approval

**Recommended Next Step (Do Not Skip Pilot):**
Approve implementing **P0 + P3 + Experiment 1** first:
1. Build the **`stem-v3`** dataset filter (`Cosmopedia auto_math_text` + filtered `openstax` excluding `young_children` + stream-shuffled `khanacademy` + boilerplate-cleaned `FineWeb-Edu >= 3.5`, removing `Simple Wikipedia`).
2. Fix the empty-prompt `fallback_start_id` mismatch in `generate.py` and add the expanded 16-prompt evaluation benchmark (including short reasoning).
3. Run a **15-minute controlled `NEXUS-20M` vs. `NEXUS-5M` 1,000-step pilot** on Colab T4 to measure exact `NEXUS-20M` VRAM, `tok/s`, and feasibility before launching multi-session training (and decide then whether to pair `NEXUS-20M` + Stage-2 SFT with lightweight local retrieval over verified OpenStax passages).

**Waiting for your approval before modifying any code, dataset scripts, or configs.**
