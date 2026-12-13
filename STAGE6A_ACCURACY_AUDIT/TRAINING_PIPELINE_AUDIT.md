# Milestone 6A — Training Pipeline Audit (`TRAINING_PIPELINE_AUDIT.md`)

**Agent:** Agent 2 — Training Pipeline Engineer  
**Target Model & Run:** `nexus-20m` (`17,465,088` parameters) — Stage-3 SFT run `nexus-20m-stem-sft-v3` (`git_commit=c30f702`, checkpoint `nexus_20m_sft_v3_run/checkpoints/best_val.pt`)  
**Mode:** Strict read-only diagnostic audit (`0` source, config, dataset, tokenizer, or checkpoint files modified).  
**Epistemic Boundary:** Every claim below strictly separates **(A) Local Code-, Log- & Probe-Verified Facts** (proven directly from `d:\NEXUS-LLM` source, `experiments/logs/nexus_20m_stem_sft_v3_report.json`, `experiments/logs/nexus_20m_stem_main_report.json`, `ORIGINAL_REQUEST.md`, and read-only `.venv\Scripts\python.exe` probes) from **(B) Drive-Artifact-Gated Uncertainties** (exact per-row statistics inside `sft_train.jsonl`, `sft_val.jsonl`, `tokenizer.json`, and `.pt` checkpoints stored only on Google Drive).

---

## 1. Executive Summary of Training Pipeline State

Stage-3 (`nexus-20m-stem-sft-v3`) resolved several mechanical Stage-2 defects: `SFTDataset` now sets `drop_truncated=True` (eliminating silent `<|eos|>` truncation), `format_sft_prompt` uses `ByteLevel`-seam-invariant `"Question: {q}\nAnswer:"` + `" {a}"` delimiters, `stem_replay` is isolated to `sft_train.jsonl` (`0` validation leakage), `--init-from` validates `tokenizer_sha256` and core `model_config` fields, and `cmd_train` / `cmd_evaluate` match exactly on `val_loss=1.479130310269471` (`ppl=4.3891`, `170,617` tokens, `31` batches, `bs=32`).

However, inspecting every line of the training, batch-construction, loss, optimization, and special-token pipelines reveals **why Stage-3 still fails severely** on science, math (`2%` GSM8K EM), CS, repetition/EOS stopping, and grounded QA while reporting a superficially low `val_loss=1.4791`:

1. **Stage-1 Distribution/Representation Drift & Likely Forgetting (`ppl 19.30 -> 28.63`, `+48.3%`) [Critical]:** Fine-tuning all `17.47M` weights for `3.35` epochs at `lr=1.2e-4` (`2.4x` Stage-1's terminal `5e-5`) with a val-extrapolated `~5,681` active tokens/step (excluding `stem_replay`), only `6.3%` `stem_replay` (`1,200` rows), and `sft_val`-only checkpoint selection caused confirmed Stage-1 distribution/representation drift (and likely forgetting pending an `Exp-0` Stage-1 Q&A baseline) monotonically through step `2000`.
2. **Severe Per-Source Gradient Imbalance (`smoltalk ~76.7%` vs `gsm8k ~16.6%`) & `val_loss=1.4791` Illusion [Critical]:** Unweighted token-mean `F.cross_entropy` gives `smoltalk` (`228.74` supervised tok/ex) `2.66x` the per-example gradient weight of `gsm8k` (`86.12` tok/ex), while `82.6%` of validation tokens come from predictable Magpie boilerplate (`smoltalk`), letting surface fluency drive `val_loss=1.4791` despite `2%` GSM8K exact match.
3. **Contradictory Grounded Context Conditioning (`1,997` Examples) [Critical]:** `build_sft_corpus` prepends BM25-retrieved `Context:` passages to `~20%` of `smoltalk` prompts while keeping context-agnostic `response` targets and masking `Context:` to `-100`, training the model to ignore `Context:` (or attend to mismatched noise), while `cmd_evaluate` weakens retrieval thresholds (`min_matched_terms=2`, no `score >= 8.0`).
4. **`<|eos|>` Gradient Sparsity (`~0.56%`) & `stem_replay` Fragment Termination [High]:** `<|eos|>` accounts for `< 0.6%` of supervised tokens against a Stage-1 prior where `<|eos|>` meant "next document follows", while `1,200` `stem_replay` rows (`prompt=""`) attach `<|eos|>` to arbitrary `<=900`-char prose openings.
5. **Multi-Turn Data Discard & Val-Observed `65.32%` Masked-Token Compute Waste [High]:** `extract_qa_pair` breaks after turn 1 on multi-turn SmolTalk, strips code fences, and pads every batch to `512` tokens (`65.32%` masked in validation; train-set exact percentage is val-extrapolated excluding `stem_replay`) without dynamic padding or packing.

---

## 2. Pipeline Audit Matrix & Verified-Clean Invariants

### 2.1 Confirmed Clean Invariants (Ruled Out as Root Causes in Stage-3)

| Component | Verified Behavior | Evidence & Read-Only Probe Confirmation |
| :--- | :--- | :--- |
| **Sequence shift & delimiter masking** | `input_ids = seq[:-1]`, `targets = seq[1:].clone()`. For Q&A (`len(prompt_ids) >= 2`), `targets[:len(prompt_ids)-1] = -100` masks all `Question:` / `Context:` / `Answer:` tokens; `targets[len(prompt_ids)-1]` predicts `resp_ids[0]` (`" ..."`) from the last token of `Answer:`. | `nexus/data/sft.py:447-454`. Probe (`task-69`): `inp=[4, 7, 6, 9, 10, 3, 0, 0]`, `tgt=[-100, -100, 9, 10, 3, -100, -100, -100]`. |
| **`ByteLevel` prompt/response seam** | `"Question: {q}\nAnswer:"` + `" {a}"` is seam-invariant under `ByteLevelPreTokenizer(add_prefix_space=False)`. | `nexus/data/sft.py:32-37, 130`; `tokenizer/train_tokenizer.py:52`. Probe (`task-59`): `p_ids + r_ids == tok.encode(p + r).ids` (`True` on ungrounded, grounded, and GSM8K). |
| **EOS retention in `SFTDataset`** | `build_sft_corpus` (`overlong_skipped=38`) and `SFTDataset(drop_truncated=True)` reject any row `> 513` tokens; kept boundary rows (`len == 513`) retain `eos_token_id` at `targets[511]`. | `nexus/data/sft.py:266-270, 412, 431-434, 453-454`. Probe (`task-74`): boundary `len=9` (`ctx=8`) yields `eos_in_tgt=1` at `targets[-1]`. |
| **Causal attention & right-padding isolation** | `CausalSelfAttention` uses lower-triangular `causal_mask` (`torch.tril`); trailing `pad_token_id=0` never leaks into valid logits or gradients (`targets[valid_len-1:] = -100`). | `nexus/model/attention.py:32-60`; `nexus/model/transformer.py:109-113`. Probe (`task-69`): changing pad tokens `[0,0] -> [12,13]` gives `valid_logits_max_diff = 0.0`, `loss_diff = 0.0`. |
| **Weight tying & AdamW deduplication** | `lm_head.weight = embeddings.token_embedding.weight`; `build_adamw` deduplicates by `data_ptr()`, putting 34 2D+ tensors (`17,424,384` params) in `weight_decay=0.05` and 66 1D tensors (`40,704` params) in `0.0`. | `nexus/model/transformer.py:57-59`; `nexus/training/optimizer.py:22-39`. Probe (`task-59`): `Params: 17465088`, `Opt groups: [34, 66] [17424384, 40704]`. |
| **LR schedule (`1.2e-4 -> 1.2e-5`)** | `configs/training_20m_sft_v3.yaml` sets `learning_rate=0.00012` (NOT `3e-4`), `min_learning_rate=0.000012`, `warmup_steps=100`, `max_steps=2000`. | `nexus/training/scheduler.py:9-49`. Probe (`task-59`): multipliers `[0.01, 1.0, 1.0, 0.587161, 0.100001, 0.1]` at steps `[0, 99, 100, 1000, 1999, 2000]`. |
| **Train-vs-eval validation parity** | Both `cmd_train` and `cmd_evaluate` use `SFTDataset`, `batch_size=32`, `drop_last=False`, `fp32` `evaluate_model`, and `sft_val.jsonl` (`0` `stem_replay` rows). | `nexus_20m_stem_sft_v3_report.json:14, 38-43`: `best_val_loss == evaluation.validation.val_loss == 1.479130310269471`. |

---

## 3. Detailed Training Pipeline Findings

### Finding TP-1 — Stage-1 Distribution/Representation Drift (`ppl 19.30 -> 28.63`) & Likely Forgetting Under Unanchored `3.35`-Epoch Full-Weight SFT
- **Finding:** Full-parameter Stage-3 SFT (`1.2e-4` peak LR, `3.35` epochs, val-extrapolated `~5.7k` active tokens/step excluding `stem_replay`, `6.3%` replay) caused confirmed Stage-1 distribution/representation drift (`ppl 19.30 -> 28.63`, `+48.3%`)—and likely catastrophic forgetting pending an `Exp-0` Stage-1 Q&A baseline—while `best_val.pt` selection solely minimized `sft_val` loss.
- **Severity:** Critical
- **Evidence:**
  - `configs/training_20m_sft_v3.yaml:6-15`: `batch_size: 32`, `gradient_accumulation_steps: 1`, `max_steps: 2000`, `learning_rate: 0.00012`, `min_learning_rate: 0.000012`, `warmup_steps: 100`, `eval_interval: 250`.
  - `configs/training_20m_main.yaml:8-10`: Stage-1 ended at `min_learning_rate: 0.00005` (`5e-5`), so Stage-3's peak LR (`1.2e-4`) is **`2.4x` Stage-1's terminal LR**.
  - `scripts/run_training.py:213-217`: `19,122` train rows with `batch_size=32`, `drop_last=True` = `597` batches/epoch (`18` examples dropped/epoch) -> `2000 / 597 = 3.350` epochs. Extrapolating from the `sft_val` mean (`177.54` active tokens/ex, excluding `stem_replay`) yields an estimated `~11.36M` active supervised tokens across `2,000` steps (`~5,681` active tokens/step; exact `sft_train` active-token count is Drive-gated).
  - `nexus/training/train.py:118-145, 246-252`: `init_from` loads Stage-1 `best_val.pt` weights and updates all `17,465,088` parameters (`optimizer.py:22-39`) without KL anchoring, frozen embeddings, or Stage-1 retention checking; `best_val.pt` is saved strictly when `sft_val` `val_loss` decreases (`1.6927 -> 1.4791` monotonically, selecting step `2000`).
  - `experiments/logs/nexus_20m_stem_main_report.json:58-61` vs `experiments/logs/nexus_20m_stem_sft_v3_report.json:61-66`: `stage1_retention` degraded from `val_loss=2.9604` (`ppl=19.3049`) to `val_loss=3.3543` (`ppl=28.6259`, **`+48.3%` perplexity jump**).
  - Note also: `last_train_loss_ema50=1.5602` > `best_val_loss=1.4791` because training applies `dropout=0.1` (`configs/model_nexus_20m.yaml:10`) AND `sft_train.jsonl` contains `1,200` `stem_replay` rows (`~3.35` loss domain) absent from `sft_val.jsonl`.
- **Observed behavior:** Stage-3 shifts the entire `14.20M`-core / `3.27M`-embedding+pos (`3,072,000` token + `196,608` pos = `3,268,608`) parameter space aggressively toward synthetic SmolTalk/GSM8K surface patterns for `3.35` epochs—representing **Confirmed Distribution/Representation Drift** (`+48.3%` Stage-1 validation perplexity) and **Likely Forgetting** of Stage-1 factual STEM knowledge (pending `Exp-0` evaluation of Stage-1 `best_val.pt` on the Q&A benchmark).
- **Why it matters:** On a `17.47M` model, shifting Stage-1 STEM pretraining (`294.9M` tokens) with `3.35` epochs of unregularized SFT risks erasing pre-trained factual recall while `sft_val` (`1.6927 -> 1.4791`) monotonically rewards the shift and selects the maximally drifted step-2000 checkpoint.
- **Root cause confidence:** Confirmed (Distribution/Representation Drift); Likely (Factual Forgetting pending `Exp-0` Stage-1 Q&A baseline)
- **Recommended fix:** Reduce SFT LR and/or horizon (e.g., `lr=3e-5` to `5e-5`, `1.5-2.0` epochs, larger effective batch via `grad_accum=2`), increase clean STEM replay share (`~15-20%` of supervised tokens or add a Stage-1 KL penalty), optionally freeze/lower-LR on tied token embeddings, and incorporate a Stage-1 retention gate (`ppl <= 22.0`) plus generative task metrics into checkpoint selection instead of `sft_val` loss alone.
- **Expected impact:** Preserves Stage-1 factual STEM knowledge while adapting to Q&A formatting, preventing `+48.3%` perplexity drift.
- **Verification test:** Evaluate intermediate checkpoints (`step 250..2000`) on `stage1_retention`, `gsm8k_test`, and closed-book STEM accuracy to verify whether forgetting accelerates after step `500-1000`. *(Requires Colab Drive checkpoints `step_*.pt`.)*

---

### Finding TP-2 — Severe Per-Source Gradient Imbalance (`smoltalk ~76.7%` vs `gsm8k ~16.6%`) & Misleading `val_loss=1.4791`
- **Finding:** Unweighted per-token `F.cross_entropy(..., reduction="mean")` lets verbose `smoltalk` responses dominate training gradients and validation loss (`82.6%` of val tokens), masking `gsm8k` arithmetic failure (`2%` EM) behind `val_loss=1.4791`.
- **Severity:** Critical
- **Evidence:**
  - `nexus/model/transformer.py:109-113`: `F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)` uses default `reduction="mean"`, dividing batch NLL by `N_valid = (targets != -100).sum()`.
  - `nexus/evaluation/evaluate.py:80-87, 102`: `evaluate_model` computes exact token-weighted mean NLL (`total_nll / total_tokens`).
  - `experiments/logs/nexus_20m_stem_sft_v3_report.json:20-23, 37-59`:
    - `gsm8k` val: `29,713` tokens / `345` examples = **`86.12` supervised tokens/example** (`val_loss=1.4934`, `ppl=4.4522`).
    - `smoltalk` val: `140,904` tokens / `616` examples = **`228.74` supervised tokens/example** (`val_loss=1.4761`, `ppl=4.3759`) — **`2.66x` more supervised tokens per example than `gsm8k`**.
    - Overall `val`: `170,617` tokens / `961` examples (`177.54` tok/ex); **`140,904 / 170,617 = 82.58%`** of val tokens are `smoltalk` vs **`17.42%`** `gsm8k`.
    - Extrapolating val mean lengths to `sft_train.jsonl` (`11,384` `smoltalk` [59.5%], `6,538` `gsm8k` [34.2%], `1,200` `stem_replay` [6.3%, up to ~200 tok/ex]): `smoltalk` contributes **`~76.7%`** of training token gradients while `gsm8k` contributes only **`~16.6%`** (less than half its `34.2%` example share). *(Exact train token shares are Drive-gated on `sft_train.jsonl`.)*
  - `nexus/data/sft.py:40-44`: `clean_gsm8k_answer` outputs prose derivations ending in `\n\nFinal Answer: \1`; the decisive numeric tokens are only a small fraction of the `86.12` tokens/example.
- **Observed behavior:** `val_loss` drops smoothly to `1.4791` (`gsm8k` `1.4934`, `smoltalk` `1.4761`), yet `gsm8k_test` achieves only `2/100` (`2%`) exact match and qualitative samples fail `2x + 5 = 15`.
- **Why it matters:** Low token-averaged NLL on `smoltalk` boilerplate (`"To solve this..."`, `"Here is..."`) and GSM8K prose templates masks catastrophic errors on the few high-leverage factual and arithmetic tokens, while under-weighting `gsm8k` gradients by `>2x` relative to example count.
- **Root cause confidence:** Confirmed
- **Recommended fix:** Compute per-example normalized loss (or up-weight `Final Answer:` / numeric reasoning spans and balance per-source token budgets), cap verbose `smoltalk` answer lengths to concise educational responses matching `17.47M` capacity, and track `Final Answer:`-span NLL alongside generative exact-match during validation.
- **Expected impact:** Prevents verbose Magpie scaffolding from starving math/factual supervision and aligns checkpoint validation metrics with exact-answer accuracy.
- **Verification test:** Run a read-only Colab script over `sft_train.jsonl` to measure exact `(targets != -100).sum()` per `source`, and compute `Final Answer:`-token-only NLL on `gsm8k` val rows.

---

### Finding TP-3 — Grounded Context (`Context:`) Training Conditioning Mismatch & Eval Threshold Divergence
- **Finding:** `build_sft_corpus` attaches BM25 passages (`Context:`) to `~20%` of `smoltalk` prompts without changing the target `response` (which ignores the context), masks `Context:` to `-100`, and `cmd_evaluate` evaluates grounded Q&A using a looser BM25 threshold than training.
- **Severity:** Critical
- **Evidence:**
  - `nexus/data/sft.py:251-265`: During dataset construction (`kind == "smoltalk"` only; `gsm8k` gets `0` grounded rows), when `rng.random() < 0.20`, `retriever.query(q_key, top_k=1, min_matched_terms=3)` attaches `format_sft_prompt(q_key, context=hits[0].text)` whenever `hits[0].score >= 8.0` and total tokens `<= 513` (`grounded=1997` in `ORIGINAL_REQUEST.md`).
  - `nexus/data/sft.py:243, 258-264`: `response` remains the **original ungrounded SmolTalk assistant message**, which was never conditioned on `hits[0].text` and frequently has zero factual relationship to the retrieved Stage-1 passage.
  - `nexus/data/sft.py:451-452`: `SFTDataset` masks the entire `Context: <passage>\nQuestion: <q>\nAnswer:` prefix (`targets[:len(prompt_ids)-1] = -100`), training the model to predict an ungrounded answer from a noisy `Context:` prefix.
  - `scripts/run_training.py:359-362`: `cmd_evaluate` queries `retriever.query(qp, top_k=1, min_matched_terms=2)` with **no `score >= 8.0` filter** (`min_matched_terms=2` vs training's `3` + `score >= 8.0`).
  - `nexus/evaluation/evaluate.py:125-137`: `evaluate_sft_sources` pools grounded and ungrounded `smoltalk` into a single `smoltalk` validation score.
  - `ORIGINAL_REQUEST.md`: Grounded eval outputs inject irrelevant contexts (plant nutrition for water cycle, Mars watercourses for ice floating, capacitor energy for RAM vs storage, quadratic formula for `2x + 5 = 15`).
- **Observed behavior:** Training conditions `1,997` examples (`~16.6%` of SmolTalk) on `"Context: <often-irrelevant passage>\nQuestion: <q>\nAnswer:" -> <context-independent answer>`, while evaluation injects even lower-score BM25 noise (`min_matched_terms=2`, no score cutoff).
- **Why it matters:** From a training-pipeline standpoint, pairing `Context:` tokens with targets that are invariant to `Context:` (and often contradicted by or unrelated to `Context:`) teaches the model either to ignore `Context:` or suffer attention interference from unrelated `~150`-token prefixes—while `sft_val` hides grounded vs ungrounded NLL degradation. *(Retrieval relevance itself is audited by Agent 3.)*
- **Root cause confidence:** Confirmed
- **Recommended fix:** Only train on `Context:` examples where the target answer is genuinely entailed by / extracted from `Context:` (or include explicit abstention / relevance-verified reading-comprehension pairs), align training and evaluation BM25 thresholds (`min_matched_terms` and minimum normalized score), and report `smoltalk_grounded` vs `smoltalk_ungrounded` validation loss separately.
- **Expected impact:** Stops teaching the model to ignore or hallucinate over `Context:` prefixes and makes grounded training measurable.
- **Verification test:** Split `sft_val.jsonl` by `prompt.startswith("Context:")` and compute `evaluate_model` separately on grounded vs ungrounded subsets, and inspect `hits[0].score` distribution across the `1,997` grounded rows in `sft_train.jsonl`/`sft_val.jsonl`.

---

### Finding TP-4 — `<|eos|>` Stop-Signal Sparsity (`~0.56%`), Stage-1 Separator Prior Conflict & `stem_replay` Fragment Termination
- **Finding:** Although Stage-3 fixed Stage-2's `>513` `<|eos|>` truncation bug, `<|eos|>` still receives only `~0.56%` of supervised token gradients against a strong Stage-1 separator prior and conflicting `stem_replay` fragment stops (`prompt=""`).
- **Severity:** High
- **Evidence:**
  - `nexus/data/shard.py:153-155`: During Stage-1 pretraining (`18,000` steps, `294.9M` tokens), `<|eos|>` (`id=3`) was appended after ~`1,040`-token docs (`~0.1%` of tokens) as a **document separator** inside continuous `512`-token windows (`ShardedTokenDataset`), so `<|eos|>` was always followed by another document rather than terminating generation.
  - `nexus/data/sft.py:429`: Every SFT sequence contains `<|eos|>` exactly once (`1` out of `~177.5` avg supervised val tokens = **`0.56%`** overall; `0.44%` in `smoltalk`, `1.16%` in `gsm8k`), weighted identically (`1x`) to every word token in `F.cross_entropy`.
  - `nexus/data/sft.py:299-328, 429`: `1,200` `stem_replay` examples (`prompt=""`) snap Stage-1 articles to `<=900` chars via `snap_to_sentence_limit` (`nexus/retrieval.py:57-68`, which can also split on abbreviations like `"e.g. "` or `"Dr. "` >=120 chars) and append `[eos_token_id]`, supervising `<|eos|>` after arbitrary ~`180`-token textbook openings.
  - `ORIGINAL_REQUEST.md`: Stage-3 qualitative outputs fail to emit `<|eos|>` on explanations (`eos=False`, `repeat_4gram=0.7619`/`0.9206`, hitting `max_new_tokens=192`).
  - *(Inference interaction, `scripts/run_training.py:317`)*: `qa_greedy` also applies `repetition_penalty=1.12` (`penalty_scope="generated"`), which penalizes generated `"."`, `"\n"`, and topic nouns, pushing the model into loops instead of clean terminal sentences where `<|eos|>` probability peaks.
- **Observed behavior:** The model learns to emit `<|eos|>` only at strongly memorized terminal templates (if reached cleanly), otherwise looping indefinitely until `max_new_tokens=192`.
- **Why it matters:** Without stronger `<|eos|>` supervision and clean non-looping answer termination, small models (`17.47M`) fail to transition into the stop state (`eos=False`).
- **Root cause confidence:** Likely (EOS sparsity + Stage-1 prior + `stem_replay` conflict are code/log-verified; exact `<|eos|>` logit trajectories and `repetition_penalty=1.0` vs `1.12` impact require Drive checkpoint inference).
- **Recommended fix:** Keep `<|eos|>` loss weight at **`1.0x`** (noting that `~0.56%` is simply the natural `1 / 177.5` mathematical consequence of `177.5`-token average answers, whereas `2x–5x` loss up-weighting risks premature truncation mid-explanation); instead, curate concise, cleanly terminated answers (which naturally raises terminal `<|eos|>` density without distorting token probabilities), remove `[eos_token_id]` supervision from truncated `<=900`-char `stem_replay` excerpts in favor of complete multi-paragraph `stem_replay` passages (or continuation without arbitrary `900`-char fragment stops), and evaluate `qa_greedy` at `repetition_penalty=1.0` to separate training EOS calibration from decoding penalty loops.
- **Expected impact:** Strengthens stop-token probability at sentence/answer completion and eliminates arbitrary mid-article `<|eos|>` noise from `stem_replay`.
- **Verification test:** Run read-only inference on `nexus_20m_sft_v3_run/checkpoints/best_val.pt` across `SFT_QA_PROMPTS` at `T=0.0, rep_penalty=1.0` logging `<|eos|>` logit rank at each step and `stopped_on_eos` rate.

---

### Finding TP-5 — Multi-Turn SmolTalk Truncation, Code-Fence Stripping & `65.32%` Masked-Token Compute Waste
- **Finding:** `extract_qa_pair` discards all turns after turn 1 in multi-turn `smoltalk` and strips code fences, while `SFTDataset` pads every batch to `512` tokens (`65.32%` masked positions) without dynamic padding or sequence packing.
- **Severity:** High
- **Evidence:**
  - `nexus/data/sft.py:104-112`: `for idx, msg in enumerate(messages[:-1]): ... break` extracts only the first `user -> assistant` pair from `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`), discarding follow-up turns.
  - `nexus/data/sft.py:47-49, 114-115`: `_strip_code_fences` removes Markdown ` ```lang ` fences, flattening code blocks into inline text in CS answers.
  - `nexus/data/sft.py:446-454` & `nexus/model/attention.py:39-68`: Every sequence is right-padded to `context_length=512` (`CausalSelfAttention` takes no key-padding mask). In Stage-3 validation (`nexus_20m_stem_sft_v3_report.json:40-42`), `170,617` out of `961 * 512 = 492,032` positions are active = **`34.68%` active supervised density (`65.32%` masked prompt + padding)**.
  - `nexus/training/train.py:179, 232`: `tokens_this_step += int(input_ids.numel())` logs padded throughput (`49,178.4 tok/s`), which—based on `sft_val`'s `34.68%` active density (val-extrapolated, excluding `stem_replay`)—overstates active supervised token throughput (`~17,055 tok/s`, **`~2.88x` lower**).
- **Observed behavior:** On validation (`65.32%` masked; extrapolated to training excluding `stem_replay`), `~65%` of Transformer compute is spent propagating hidden states on masked prompt/pad positions, while multi-turn educational follow-ups are silently dropped.
- **Why it matters:** While causal masking proves pad tokens cause `0.0` mathematical corruption (`task-69`), dynamic batch padding (to `max_len` in batch) or packed sequences with block-diagonal causal masks would recover `~2x` training throughput or allow larger batch sizes / longer horizons within the same Colab budget.
- **Root cause confidence:** Confirmed
- **Recommended fix:** Add dynamic per-batch padding (`collate_fn` padding to `max_valid_len` in batch) or block-diagonal packed SFT batches; report both padded and active supervised `tokens_per_sec` in `train.py`; decide explicitly whether multi-turn SmolTalk conversations should be kept as multi-turn `Question:/Answer:` threads or restricted to single-turn datasets.
- **Expected impact:** Cuts wasted padding FLOPs by `~40-55%` and makes training telemetry accurately reflect supervised token throughput.
- **Verification test:** Measure actual sequence length (`valid_len`) percentiles (`p50/p90/max`) on `sft_train.jsonl` and verify `<1e-6` loss parity between fixed-512 padding and dynamic batch padding.

---

### Finding TP-6 — Defensive Training, Tokenizer Verification & Resume Edge-Case Gaps
- **Finding:** Several secondary pipeline gaps reduce observability and reproducibility across runs: unverified `tokenizer.json` SHA-256 at train/prepare time, truthiness fallback on `pad_id`, unlogged `GradScaler` skip counts with unconditional `scheduler.step()`, partial `init_from` config checks, and multi-epoch resume RNG drift.
- **Severity:** Medium
- **Evidence:**
  - `scripts/prepare_sft.py:28-35` & `scripts/run_training.py:59-64, 225`: `prepare_sft.py` reads `tokenizer_sha256` from `tokenizer_config.json` instead of hashing `tok_json` with `sha256_file`, and `run_training.py` passes `manifest`'s hash to `train_model` without verifying `sha256_file(args.tokenizer_json)`. (Note: Stage-3 logs confirm `ae748482...` matched across Stage-1, Stage-2, and Stage-3, so this did NOT trigger in Stage-3.)
  - `scripts/run_training.py:61`: `pad_id = tok.token_to_id("<|pad|>") or 0` uses `or 0`, silently masking a missing (`None`) `<|pad|>` token instead of checking `if pad_id is None:` like `<|eos|>` (`lines 62-63`).
  - `nexus/training/train.py:207-212`: `scaler.step(optimizer); scaler.update(); scheduler.step()` advances `scheduler` even when `GradScaler` skips an `fp16` overflow step, and `metrics.jsonl` logs `grad_scale` every `50` steps (`line 237`) without counting overflow skips. *(If `gradient_accumulation_steps > 1` were enabled later, `scaled_loss = loss / grad_accum` at line 189 would also weight variable-valid-token micro-batches equally rather than by `valid_tokens`.)*
  - `nexus/training/train.py:131-145`: `init_from` checks 7 `arch_keys` (`vocab_size`, `context_length`, `n_layers`, `n_heads`, `d_model`, `d_ff`, `weight_tying`) but omits `activation`, `norm_type`, `positional_encoding`, `bias`.
  - `nexus/training/train.py:153-156`: On `--resume-from`, advancing `for _ in range(data_batch_offset % len(train_loader)): next(batch_iter)` over a `shuffle=True` DataLoader uses the mid-epoch RNG state rather than the epoch-start shuffle order across epoch boundaries.
- **Observed behavior:** None of these caused Stage-3's accuracy collapse directly (`grad_accum=1`, `ae748482...` matched, run completed without resuming), but they create silent footguns for Stage-3 recovery experiments.
- **Why it matters:** Ensures future recovery runs fail fast on tokenizer/config mismatches, track `fp16` overflow skips accurately, and normalize `grad_accum > 1` batches properly by valid token count.
- **Root cause confidence:** Confirmed
- **Recommended fix:** Compute `sha256_file(args.tokenizer_json)` in `prepare_sft.py` and `run_training.py`; replace `or 0` with explicit `is None` validation; track `GradScaler` scale-drop events and guard `scheduler.step()` when `optimizer.step()` was skipped; normalize `grad_accum` loss by total valid tokens; and add `bias`/`activation`/`norm_type`/`positional_encoding` to `arch_keys`.
- **Expected impact:** Eliminates silent configuration/tokenizer drift and guarantees exact token-weighted gradient accumulation when `grad_accum > 1` is used in accuracy recovery.
- **Verification test:** Add unit tests in `tests/test_sft_pipeline.py` verifying (a) `run_training.py` rejects a swapped `tokenizer.json` whose `sha256_file` mismatches `manifest`, (b) `grad_accum=2` with unequal valid-token batches matches single-batch `grad_accum=1` gradients.

---

## 4. Mandatory Technical Questions (Training Pipeline Scope)

### Q1. Is the model learning the correct answer format?
**Partially on surface syntax, failing on completion and grounding.**  
In `SFTDataset` (`nexus/data/sft.py:32-37, 130, 448-454`), every Q&A sample trains on `"Question: {q}\nAnswer:"` (masked to `-100`) -> `" {a}<|eos|>"` (unmasked), with verified `ByteLevel` seam invariance (`task-59`). On `gsm8k`, `clean_gsm8k_answer` (`sft.py:43`) teaches `\n\nFinal Answer: <num>`. However, three pipeline behaviors undermine format learning:
1. `1,200` `stem_replay` examples use `prompt=""` (`sft.py:320`), reinforcing raw Stage-1 prose continuation without `Question:/Answer:`.
2. `1,997` grounded `smoltalk` rows attach `Context: <passage>\n` to answers that ignore `Context:` (`TP-3`).
3. Qualitative samples show the model starts in answer style (`"Photosynthesis is..."`, `"The water cycle is..."`) but frequently loops or fails to reach `\n\nFinal Answer:` / `<|eos|>`.

### Q2. Is the model being trained on the intended answer tokens?
**Mechanically yes (`targets` alignment is exact), but distributionally distorted.**  
Code inspection and probe `task-69` prove `input_ids = seq[:-1]` and `targets = seq[1:]` align cleanly: `Question:`, `Context:`, and `Answer:` delimiter tokens are all masked to `-100`, `targets[len(prompt_ids)-1]` is `resp_ids[0]` (starting with `" "`), and trailing pad tokens (`0`) are masked to `-100` with `0.0` leakage (`task-69`).  
However, **distributional weighting** in `F.cross_entropy(..., reduction="mean")` (`transformer.py:109-113`) gives `smoltalk` (`228.74` supervised tok/ex) `~76.7%` of all training token gradients vs only `~16.6%` for `gsm8k` (`86.12` tok/ex, despite `34.2%` example share) (`TP-2`), and on grounded examples `Context:` is paired with ungrounded SmolTalk targets (`TP-3`). Additionally, multi-turn SmolTalk conversations are truncated to turn 1 only (`TP-5`).

### Q3. Is EOS being learned and generated correctly?
**Supervision is now present on 100% of kept SFT rows, but EOS generation fails due to gradient sparsity, Stage-1 prior conflict, `stem_replay` fragment stops, and decoding loops.**  
Unlike Stage-2, Stage-3 (`build_sft_corpus` `sft.py:266-270` + `SFTDataset(drop_truncated=True)` `sft.py:412, 431-434`) drops all `>513`-token examples (`overlong_skipped=38`), so every kept sample contains `eos_token_id=3` in `targets` (verified even at `len == span`, `task-74`). Yet qualitative samples hit `max_new_tokens=192` with `eos=False` (`repeat_4gram=0.7619`/`0.9206`). Training-pipeline causes (`TP-4`): (a) `<|eos|>` is only `~0.56%` (`1 / 177.5`) of supervised tokens, competing against Stage-1's `294.9M`-token prior where `<|eos|>` was a mid-stream document separator; (b) `1,200` `stem_replay` rows teach `<|eos|>` after arbitrary `<=900`-char prose openings; and (c) once the model fails to reach a clean concluding sentence (compounded in eval by `repetition_penalty=1.12` on `qa_greedy`), `<|eos|>` probability never spikes.

### Q8. Are prompt formats consistent between training and inference?
**Yes for ungrounded Q&A (`format_sft_prompt` parity fixed in Stage-3), but inconsistent in grounded retrieval thresholds and Stage-1 continuation prompts.**  
Both `sft.py:32-37, 130` (`build_sft_corpus`) and `scripts/run_training.py:169, 296, 362` (`cmd_evaluate`, `_evaluate_gsm8k_test`) now call the shared `format_sft_prompt(question, context=...)` helper, eliminating Stage-2's missing-`\n\n` bug. However:
1. For **grounded Q&A**, training (`sft.py:256-257`) requires `min_matched_terms=3` AND `hits[0].score >= 8.0`, whereas `cmd_evaluate` (`run_training.py:360`) uses `min_matched_terms=2` with **no minimum score**, feeding much noisier `Context:` prefixes at inference (`TP-3`).
2. `cmd_evaluate` (`run_training.py:295-309`) also runs 6 `STAGE1_CONTINUATION_PROMPTS` without `format_sft_prompt` (`(p, p)`), testing Stage-1 continuation alongside SFT Q&A.

### Q11. Is the Stage-3 checkpoint better than Stage-1 on a genuinely identical evaluation set?
**On Stage-1's identical held-out validation shards, Stage-3 is markedly WORSE (`ppl 19.30 -> 28.63`, `+48.3%`); on SFT Q&A (`sft_val`) and `gsm8k_test`, Stage-1 was never evaluated in the logs.**  
- **Verified identical comparison (`stage1_retention`):** Evaluating on the exact same `stem_v3_main` validation shards (`num_tokens=2,750,464`, `num_examples=5,372`), Stage-1 `best_val.pt` scored `val_loss=2.9604` (`ppl=19.3049`, `nexus_20m_stem_main_report.json:58-60`), whereas Stage-3 `best_val.pt` degraded to `val_loss=3.3543` (`ppl=28.6259`, `nexus_20m_stem_sft_v3_report.json:61-65`) — a **`+0.394` nat / `+48.3%` perplexity regression** (`TP-1`).
- **Missing baseline comparison (Drive-gated):** Neither `sft_val.jsonl` (`1.4791` vs Stage-1 zero-shot) nor `gsm8k_test` (`2/100` = `2%`) nor `SFT_QA_PROMPTS` has a logged Stage-1 `best_val.pt` baseline under identical `format_sft_prompt` formatting; obtaining that baseline requires read-only evaluation of Stage-1 `nexus_20m_main_run/checkpoints/best_val.pt` on Drive.

*(Note on Q9, Q10, Q12 from training-pipeline evidence: Stage-1 distribution/representation drift `+48.3%` and likely forgetting (`TP-1`), `smoltalk` `76.7%` token dominance (`TP-2`), and `1,997` mismatched `Context:` rows (`TP-3`) are the highest-impact training-pipeline defects; full cross-domain synthesis across dataset quality, retrieval, and generation belongs to `ROOT_CAUSE_ANALYSIS.md` / Agent 5.)*
