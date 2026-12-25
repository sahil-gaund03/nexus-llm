# NEXUS-LLM Stage-2.1 SFT Pipeline Audit (`SFT_PIPELINE_AUDIT.md`)

**Audit Scope:** Area 2 (Training: SFT labels, prompt masking, EOS handling, padding, attention, precision, optimization & capacity) and Area 5 (Inference: prompt formatting, sampling, repetition penalty, stopping criteria & decoding).  
**Audited Run:** Stage-2 Educational Q&A SFT (`nexus-20m-stem-sft`, git commit `8979781`, `17,465,088` parameters, `2,000` steps, `last_train_loss=1.6267`, `best_val_loss=1.8064`, `perplexity=6.0884`, `21,400` train / `1,127` val examples, Tesla T4 `fp16`, `779.018s`).  
**Epistemic Standard:** Every finding strictly separates **(A) Code- & Log-Verified Facts** (proven directly from `D:\NEXUS-LLM` source, read-only Python probes, and verbatim Colab outputs in `ORIGINAL_REQUEST.md`) from **(B) Drive-Artifact-Gated Uncertainties** (requiring read-only Colab/Drive probes on `sft_train.jsonl`, `sft_val.jsonl`, `tokenizer.json`, or `.pt` checkpoints absent from `D:\NEXUS-LLM`).

---

## 1. Artifact Availability & Baseline Verification

| Artifact Category | Status in `D:\NEXUS-LLM` | Verified Local / Colab Facts |
| :--- | :--- | :--- |
| **Source, configs, notebook, tests** | **Present locally** | `nexus/data/sft.py`, `nexus/training/*.py`, `nexus/model/*.py`, `nexus/evaluation/*.py`, `scripts/run_training.py`, `configs/training_20m_sft.yaml`, `configs/model_nexus_20m.yaml`, `notebooks/nexus_colab_training.ipynb`, `tests/test_*.py` |
| **Stage-1 20M report** | **Present locally** | `experiments/logs/nexus_20m_stem_main_report.json` (`18,000` steps, `294,912,000` tokens seen, `best_val_loss=2.9604`, `ppl=19.30`, `tokenizer_sha256=ae748482...`) |
| **Stage-2 Colab SFT outputs** | **Quoted verbatim** | Run metadata, training config, eval metrics (`num_tokens=242689`, `num_batches=36` vs `71`), val curve (`250..2000`), and 16 prompt names (`ORIGINAL_REQUEST.md:46-50`) |
| **Checkpoints, tokenizer, SFT JSONLs** | **Absent locally (Drive)** | `/content/drive/MyDrive/nexus-llm-runs/{nexus_20m_main_run,nexus_20m_sft_run}/checkpoints/best_val.pt`, `stem_v3_main_tokenizer/tokenizer.json`, `stem_v3_sft_data/sft_{train,val}.jsonl` |

---

## 2. Executive Summary of Findings

| ID | Area | Problem Summary | Severity | Test Seam Impact |
| :--- | :--- | :--- | :--- | :--- |
| **T1** | Training (Data/EOS) | `SFTDataset` silently truncates trailing `<|eos|>` when `prompt + resp + eos > 513` and right-truncates prompts `> 497` | **Critical** | `test_sft_pipeline.py:42-71` (new edge cases) |
| **T2** | Training (Masking/Replay) | `stem_replay` supervises `<|eos|>` after arbitrary `text[:1600]` mid-sentence cuts (`<=513` tok), truncates `<|eos|>` (`>513`), & takes ~100% token density (causal shift matches Stage-1) | **High** | `test_sft_pipeline.py:68-71` locks `prompt=""` shift |
| **T3** | Training (Loss/Padding) | Per-batch mean NLL over `42.06%` active tokens weights long `stem_replay` docs heavily; `57.94%` padding compute wasted | **Medium** | Loss reduction invariant; causal mask verified clean |
| **T4** | Training (Init/Precision) | `--init-from` skips `tokenizer_sha256`/`model_config` checks; `fp16` `GradScaler` skips unlogged; eval/gen run `fp32` | **Medium** | `test_sft_pipeline.py:205-222` |
| **T5** | Training (Opt/Capacity) | Unsmoothed `last_train_loss=1.6267` masks `2.99`-epoch trajectory; no Stage-1 retention check; `14.20M` core capacity ceiling | **High** | Config/metrics logging only |
| **I1** | Inference (Prompting) | `cmd_evaluate` & `generate_tokens` omit SFT's `"\n\n"` prompt boundary and mix Stage-1 prefixes with questions | **Critical** | `test_sft_pipeline.py:29-32` locks `f"{q}\n\n"` |
| **I2** | Inference (Sampling) | `_apply_repetition_penalty` penalizes prompt tokens (`1.15`), suppressing numbers, units, variables, and domain nouns | **High** | `test_generation.py:69-83` explicitly asserts prompt penalty |
| **I3** | Inference (Decoding) | Single stochastic decode (`T=0.6`, `top_k=25`, reused `seed=42`) with no greedy baseline and `max_new_tokens=96` cutoff | **Medium** | `run_training.py` CLI / notebook defaults |
| **I4** | Inference (Stopping) | EOS-only stopping corrupted by T1/T2 and hidden by `skip_special_tokens=True`; `512` context slide did NOT fire in eval | **High** | `test_generation.py:39-50` |

---

## 3. Area 2 Audit: Training Pipeline

### Finding T1 — Silent `<|eos|>` Removal and Prompt Right-Truncation in `SFTDataset`

- **Evidence**
  - **Code-verified (`nexus/data/sft.py:277-296`):** With `context_length=512` (`configs/model_nexus_20m.yaml:5`), `SFTDataset.__init__` sets `span = context_length + 1 = 513`, `reserve_resp = min(16, max(2, span // 2)) = 16`, and `max_prompt = max(0, span - reserve_resp) = 497`.
    - Lines `290-291`: `if len(prompt_ids) > max_prompt: prompt_ids = prompt_ids[:max_prompt]` right-truncates any prompt longer than `497` tokens, discarding the end of the question and the `"\n\n"` separator.
    - Lines `285, 293`: `resp_ids = list(encode_fn(row["response"])) + [eos_token_id]`, followed by `full = (prompt_ids + resp_ids)[:span]`. Whenever `len(prompt_ids) + len(resp_ids) > 513`, Python slicing `[:span]` **silently drops `<|eos|>`** (and the response tail) while retaining the truncated example in `self.samples`.
    - Lines `295-296`: Only `valid_len <= len(prompt_ids) + 1` (i.e., empty response with at most `[eos_token_id]`) is skipped.
  - **Read-only synthetic probe output (`.venv\Scripts\python.exe` against `SFTDataset`):**
    - `SFT_CASE_0` (prompt `505` tokens, response `20` tokens + EOS): `input_shape=(512,), sup_tokens=16, has_eos_in_target=False, first_tgt=-100, last_tgt=20` — prompt was right-truncated to `497`, response was cut to `16` tokens, and `<|eos|>` disappeared from `targets`.
    - `SFT_CASE_1` (prompt `100`, response `413` + EOS = `514 > 513`): `input_shape=(512,), sup_tokens=413, has_eos_in_target=False, first_tgt=-100, last_tgt=20` — `<|eos|>` dropped.
    - `SFT_CASE_2` (prompt `100`, response `412` + EOS = `513 == span`): `input_shape=(512,), sup_tokens=413, has_eos_in_target=True, first_tgt=-100, last_tgt=3` — `<|eos|>` preserved only at `targets[-1]`.
  - **Drive-gated uncertainty (`P-D2`):** `extract_qa_pair` enforces `max_prompt_chars=400` and `max_response_chars=1400` (`sft.py:47-48`, which typically encode to ~`350–420` BPE tokens in English prose), whereas `stem_replay` slices `text[:1600]` (`sft.py:191`). Consequently, the exact `% > 513` `<|eos|>`-truncation rate on `smoltalk` and `gsm8k` could be modest (e.g., affecting only denser math/symbol-heavy rows) and remains **magnitude-gated on the Drive `P-D2` probe** (unlike `stem_replay` `text[:1600]`, which systematically supervises mid-sentence `<|eos|>` whenever `<= 513` tokens). Exact rates in `sft_train.jsonl` and `sft_val.jsonl` require running the Drive probe below.

- **Root cause or uncertainty**
  - `SFTDataset` enforces a fixed `512`-token context window by blind slice truncation `(prompt_ids + resp_ids)[:span]` after appending `[eos_token_id]`, rather than filtering overlong examples or ensuring `<|eos|>` retention when truncating. Exact prevalence across the `21,400` train / `1,127` val examples is bounded uncertainty pending the Colab tokenization probe below.

- **Severity**
  - **Critical** — directly corrupts end-of-answer stop-signal learning on the longest multi-step reasoning and explanatory examples, driving unstopped rambling, semantic repetition, and topic drift until `max_new_tokens` is hit.

- **Recommended fix**
  - In `build_sft_corpus` / `SFTDataset`, measure tokenized length (`len(prompt_ids) + len(resp_ids) <= span`) with the target `tokenizer.json` and **drop** (or split at complete sentence boundaries during curation) examples exceeding `context_length + 1`, rather than silently slicing off `<|eos|>` or the tail of the prompt. If truncation is ever kept as a fallback, preserve `[..., eos_token_id]` at index `span - 1` or drop any example where `eos_token_id` cannot fit.

- **Expected impact**
  - Eliminates truncated answer targets without `<|eos|>`, restoring clean end-of-answer calibration on long explanations and preventing prompts from losing their final question clause and `"\n\n"` delimiter.

- **Verification test**
  - Add a unit test in `tests/test_sft_pipeline.py` asserting that every kept sample in `SFTDataset` contains `eos_token_id` in `targets` (or that overlong samples are rejected cleanly when `drop_truncated=True`), and run the read-only Colab probe below on Drive artifacts:
    ```python
    import json
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json")
    for name in ["sft_train.jsonl", "sft_val.jsonl"]:
        p = f"/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_data/{name}"
        stats = {}
        for line in open(p, encoding="utf-8"):
            r = json.loads(line); src = r.get("source", "unknown")
            s = stats.setdefault(src, {"n": 0, "prompt_gt_497": 0, "total_gt_513_no_eos": 0})
            lp = len(tok.encode(r.get("prompt", "")).ids)
            lr = len(tok.encode(r["response"]).ids) + 1
            s["n"] += 1
            s["prompt_gt_497"] += int(lp > 497)
            s["total_gt_513_no_eos"] += int(min(lp, 497) + lr > 513)
        print(name, stats)
    ```

---

### Finding T2 — `SFTDataset` Prompt-Masking Edge Cases & Arbitrary Mid-Sentence `<|eos|>` on `stem_replay`

- **Evidence**
  - **Code-verified (`nexus/data/sft.py:191, 198, 285, 298-308`):**
    - For Q&A rows (`len(prompt_ids) >= 2`), `seq = padded`, `input_ids = seq[:-1]`, `targets = seq[1:].clone()`, `targets[:len(prompt_ids) - 1] = -100`, `targets[valid_len - 1:] = -100`. Thus `input_ids[len(prompt_ids) - 1]` is `prompt_ids[-1]` and `targets[len(prompt_ids) - 1]` is `resp_ids[0]` (exact next-token shift).
    - For `stem_replay` (`sft.py:198`), `prompt` is `""` (`len(prompt_ids) == 0`). Because `if len(prompt_ids) > 1` is False, `targets` is unmasked from index `0`: `input_ids[0] = resp_ids[0]`, `targets[0] = resp_ids[1]`. This is **standard autoregressive causal LM shifting** — identical to Stage-1 `ShardedTokenDataset` (which also has no `<|bos|>` token, so position `0` conditions on the first token and predicts token `1`), NOT a masking bug or unintended drop of `resp_ids[0]`.
    - When `len(prompt_ids) == 1`, `if len(prompt_ids) > 1` is also False, so `targets[0] = resp_ids[0]` (correct for 1-token prompt).
    - The actual defects on `stem_replay` are: (a) `text[:1600]` (`sft.py:191`) makes an arbitrary mid-word/mid-sentence character cutoff and `SFTDataset` appends `[eos_token_id]` (`sft.py:285`), supervising `<|eos|>` right after an incomplete fragment whenever total length is `<= 513` tokens; (b) whenever total length is `> 513` tokens, `<|eos|>` is truncated per Finding T1; and (c) `prompt=""` leaves ~100% of non-pad positions unmasked (`~400–512` supervised tokens/example), amplifying `stem_replay` gradient share (see Finding T3).
  - **Read-only synthetic probe output:**
    - `SFT_CASE_3` (`len(prompt_ids)=1`, `resp=3 + eos`): `sup_tokens=4, has_eos_in_target=True, first_tgt=20, last_tgt=-100`.
    - `SFT_CASE_4` (`len(prompt_ids)=0`, `resp=513 + eos`): `sup_tokens=512, has_eos_in_target=False, first_tgt=20, last_tgt=20` (confirming standard Stage-1-equivalent autoregressive shift `targets[0] = resp_ids[1]` and `<|eos|>` truncation when `> 513`).

- **Root cause or uncertainty**
  - `stem_replay` reuses `SFTDataset` by setting `prompt=""` on raw `text[:1600]` substrings (`sft.py:191, 198`) instead of sentence-boundary chunking or keeping replay as Stage-1-style continuation without forced mid-sentence `<|eos|>`. Exact percentage of `stem_replay` rows `<= 512` tokens vs `> 512` tokens is gated on Drive (`sft_train.jsonl` + `tokenizer.json`).

- **Severity**
  - **High** — corrupts `<|eos|>` calibration in the opposite direction of T1 (teaching premature stopping mid-phrase) while reinforcing unprompted textbook continuation rather than Q&A instruction following.

- **Recommended fix**
  - Replace arbitrary `text[:1600]` slicing with sentence-boundary-aligned complete passages (or drop trailing incomplete sentences) for `stem_replay`, and either format replay with an explicit continuation/topic prompt or omit artificial `<|eos|>` on truncated passages. Note that `tests/test_sft_pipeline.py:68-71` currently locks `prompt=""` masking behavior (`targets[0] == resp_ids[1]`), so any change to `SFTDataset` for `prompt=""` requires updating that test assertion.

- **Expected impact**
  - Prevents the model from learning to terminate mid-sentence with `<|eos|>` while reducing unprompted essay drift when answering short Q&A prompts.

- **Verification test**
  - Extend the Drive probe in T1 to measure `stem_replay` token-length distribution (`<= 512` vs `> 512`) and verify sentence-terminal punctuation before `<|eos|>` on all retained replay rows; add a unit test confirming no `stem_replay` sample terminates mid-word/mid-sentence before `<|eos|>`.

---

### Finding T3 — Per-Batch Token-Count Loss Weighting, Low Active Token Density (`42.06%`), and Unmasked Padding Compute

- **Evidence**
  - **Code-verified (`nexus/model/transformer.py:109-113`, `nexus/model/attention.py:31-68`, `nexus/data/sft.py:298-308`):**
    - `NexusTransformer.forward` computes `F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)` using PyTorch's default `reduction="mean"`, which divides total batch NLL by `N_valid = (targets != -100).sum()` in that micro-batch (`32` examples).
    - `CausalSelfAttention` registers only a lower-triangular causal buffer `causal_mask` (`attention.py:32-37, 59-60`) and takes no key-padding mask (`pad_token_id=0`).
  - **Read-only synthetic probe output (`PADDING_MASK_PROBE`):**
    - Comparing `[10, 11, 12, 3, 0, 0, 0, 0]` vs `[10, 11, 12, 3, 99, 99, 99, 99]` on `NexusTransformer` (`NEXUS-20M`, `eval()` mode):
      - `valid_pos_diff = 0.00e+00` (causal `tril` strictly isolates valid positions `0..3` from trailing pad positions `4..7`).
      - `pad_pos_diff = 1.2845` (trailing pad positions compute hidden states/logits, which are excluded from loss solely via `targets[valid_len - 1:] = -100`).
  - **Verbatim Colab numbers (`ORIGINAL_REQUEST.md:48, 50`):**
    - Validation evaluated `1,127` examples (`577,024` context positions at `T=512`) and recorded `num_tokens = 242,689` active supervised tokens = **`215.34` supervised tokens/example** (`42.06%` active loss density; `57.94%` masked `prompt` + `pad`).

- **Root cause or uncertainty**
  - Because `F.cross_entropy` normalizes by active tokens per batch (`N_valid`) rather than per-example or global token count:
    1. Long `stem_replay` rows (`prompt=""`, ~`400–512` supervised tokens) contribute **4x–10x more tokens (and thus gradient)** per example than concise Q&A responses (`~30–100` supervised tokens), biasing updates toward textbook prose continuation.
    2. Micro-batches with fewer total valid tokens amplify the gradient on each individual token in that batch (`1 / N_valid`).
    3. Every training step pads all sequences to `512`, spending `~57.94%` of Transformer FLOPs on masked prompt/pad positions (note: causal attention means padding does *not* leak mathematically into valid logits, so this is a compute-efficiency and gradient-weighting issue, not an attention leakage bug).
  - Exact per-source supervised token share (`smoltalk` vs `gsm8k` vs `stem_replay`) in `sft_train.jsonl` and `sft_val.jsonl` is gated on Drive.

- **Severity**
  - **Medium** — skews effective training distribution toward `stem_replay` and causes unnecessary padding overhead, though causal attention masking itself is mathematically sound.

- **Recommended fix**
  - Consider either sequence packing (with block-diagonal attention mask if multi-example packing is adopted) or dynamic batch padding to `max_len_in_batch` for compute efficiency, and test example-balanced or source-balanced loss weighting (or down-weighting `stem_replay` to `<=5–10%` of supervised tokens) so `stem_replay` does not dominate Q&A gradients.

- **Expected impact**
  - Reduces `stem_replay` gradient dominance over Q&A/math examples and reduces wasted pad-token FLOPs by ~40–55% under dynamic padding.

- **Verification test**
  - Run a read-only Colab probe computing `sum((targets != -100))` broken down by `source` (`smoltalk`, `gsm8k`, `stem_replay`) on `sft_train.jsonl` and `sft_val.jsonl` to quantify exact supervised-token share per source.

---

### Finding T4 — Unvalidated `--init-from` Weight Transfer and `fp16` Training vs `fp32` Evaluation/Inference Mismatch

- **Evidence**
  - **Code-verified (`nexus/training/train.py:86-119, 153-185, 214-216`, `nexus/training/checkpoint.py:113-133`, `nexus/evaluation/evaluate.py:34`, `nexus/evaluation/generate.py:87`):**
    - `train.py:117-118`: `elif init_from is not None and Path(init_from).is_file(): load_checkpoint(init_from, model=model, map_location=device, restore_rng=False)`.
    - `checkpoint.py:124` loads `ckpt["model_state_dict"]`, and `train.py:118` discards the returned `ckpt` dict without checking `ckpt.get("tokenizer_sha256") == tokenizer_sha256` or `ckpt.get("model_config") == asdict(model_config)`.
    - `train.py:98-99, 153-181`: Training runs under `torch.amp.autocast(device_type="cuda", dtype=torch.float16)` + `GradScaler`. `GradScaler` overflow/skipped optimizer steps are not logged (`scaler.get_scale()` is only saved in checkpoints, never written to `metrics.jsonl`).
    - `evaluate.py:34` and `generate.py:87`: Both `evaluate_model` (called mid-training at `train.py:214` and standalone at `run_training.py:191`) and `generate_tokens` run in **`fp32`** without `torch.amp.autocast`.
  - **Verbatim Colab numbers (`ORIGINAL_REQUEST.md:48, 50`):**
    - `tokenizer_sha256` matches Stage-1 (`ae748482...` in both `nexus_20m_stem_main_report.json:17` and Stage-2 metadata), and `parameter_count=17465088` matches `NEXUS-20M`. However, `scaler_state_dict` inside `best_val.pt` (e.g., whether `fp16` scale collapsed due to overflows) is only on Drive.

- **Root cause or uncertainty**
  - By inspection, `--init-from` lacks defensive metadata validation (currently safe only by manual notebook path discipline), and `train_model` omits `GradScaler` health telemetry. Whether `fp16` training experienced frequent step-skips or diverged numerically from `fp32` eval cannot be determined without reading `nexus_20m_sft_run/checkpoints/best_val.pt` (`scaler_state_dict`) and `metrics.jsonl` on Drive.

- **Severity**
  - **Medium** — silent tokenizer/config mismatch on `--init-from` is a footgun for future runs; `fp16`/`fp32` mismatch is low-risk for `val_loss` (`evaluate_model` already runs `fp32` both during training and standalone eval, matching to `1.46e-8`), unless `GradScaler` skipped many steps during training.

- **Recommended fix**
  - Validate `ckpt["tokenizer_sha256"]` and `ckpt["model_config"]` inside `train_model` when `init_from` is provided (raising `ValueError` on mismatch unless explicitly overridden), and log `grad_scale` / skipped-step count in `metrics.jsonl`. Optionally evaluate `bf16` on supported GPUs or keep `fp32` eval parity.

- **Expected impact**
  - Prevents silent initialization with incompatible Stage-1 tokenizers/architectures and makes `fp16` stability observable.

- **Verification test**
  - Add a unit test in `tests/test_sft_pipeline.py` verifying `--init-from` rejects mismatched `tokenizer_sha256` or `model_config`; inspect `scaler_state_dict["scale"]` in `nexus_20m_sft_run/checkpoints/best_val.pt` on Drive via read-only `torch.load(..., map_location="cpu", weights_only=False)`.

---

### Finding T5 — Unsmoothed `last_train_loss` Reporting, `2.99`-Epoch Optimization Horizon, Stage-1 Forgetting Risk, and `17.47M` Capacity Ceiling

- **Evidence**
  - **Code-verified (`configs/training_20m_sft.yaml`, `configs/model_nexus_20m.yaml`, `nexus/training/train.py:57-59, 146-188`, `scripts/run_training.py:143-148`, `nexus/training/scheduler.py:21-29`):**
    - `21,400` train examples with `batch_size=32` and `drop_last=True` (`run_training.py:147`) yields `21,400 // 32 = 668` batches/epoch (`21,376` examples/epoch; `24` remainder examples dropped per shuffled epoch).
    - `max_steps=2000` corresponds to `2,000 / 668 = 2.994` epochs (`64,000` example presentations; `32,768,000` padded token positions).
    - `train.py:188`: `last_train_loss = accum_loss` records only the **single final mini-batch** at step `2000` (not an EMA or interval mean).
    - LR schedule (`training_20m_sft.yaml:9-12`): `1.5e-4` peak (`30%` of Stage-1's `5e-4`), `100`-step warmup, cosine decay to `1.5e-5`, `weight_decay=0.05`, `grad_clip=1.0`.
  - **Read-only parameter breakdown probe (`NEXUS-20M`):**
    - `total = 17,465,088` parameters (`weight_tying=True`):
      - `token_embedding` (tied with `lm_head`): `3,072,000` (`8000 × 384`)
      - `position_embedding`: `196,608` (`512 × 384`)
      - Core `blocks` (`8` layers, `n_heads=6`, `d_model=384`, `d_ff=1536`): `14,195,712` (`14.20M`) + `ln_final`: `768`.
  - **Verbatim Colab & Stage-1 report numbers (`ORIGINAL_REQUEST.md:48,50`, `nexus_20m_stem_main_report.json:12-14, 22`):**
    - Stage-1 trained `18,000` steps (`294,912,000` tokens = `~5.45` epochs on `54.1M` tokens), reaching `best_val_loss=2.9604` (`ppl=19.30`).
    - Stage-2 SFT `val_loss` decreased **monotonically** at every eval checkpoint: `[(250, 1.9649), (500, 1.9104), (750, 1.8761), (1000, 1.8525), (1250, 1.8329), (1500, 1.8212), (1750, 1.8125), (2000, 1.8064)]`.
    - `last_train_loss=1.6267` vs `best_val_loss=1.8064` (`0.18` nat gap) reflects single-batch variance at step 2000 rather than demonstrated validation divergence.
  - **Drive-gated uncertainty:** Full `metrics.jsonl` train loss trajectory (`50..2000` every 50 steps) and Stage-2 checkpoint's loss on Stage-1's held-out `stem_v3_main` validation split (`val.jsonl` / shards) are on Drive, so exact Stage-1 catastrophic forgetting cannot be quantified locally.

- **Root cause or uncertainty**
  - Two distinct factors interact:
    1. **Optimization/telemetry:** SFT did not overfit on `val_loss` (which dropped monotonically through step `2000`), and `last_train_loss` is noisy single-batch telemetry. However, SFT lacked any Stage-1 validation forgetting check (`stem_v3_main` val loss) and trained on a mix heavily diluted by noisy/truncated data (`Findings T1–T2`).
    2. **Architectural capacity ceiling:** With only `14.20M` core transformer parameters (`8` layers, `d_model=384`) and no calculator/tool use, `NEXUS-20M` faces a steep capacity limit on multi-step GSM8K arithmetic (`7,027` rows = `31.2%` of SFT corpus) and broad encyclopedic factual recall — explaining why lower NLL on surface phrasing (`val_loss=1.8064`) does not translate into accurate multi-step arithmetic or reliable factual answers.

- **Severity**
  - **High** — `14.20M` core capacity bounds multi-step math/factual ceiling regardless of SFT tuning, while missing smoothed train loss and Stage-1 forgetting telemetry obscure training dynamics.

- **Recommended fix**
  - Log a rolling `50`-step mean train loss alongside instantaneous step loss in `train.py`; evaluate Stage-1 `stem_v3_main` validation loss before and after SFT to measure forgetting; calibrate Stage-3 expectations and SFT data complexity to a `14.20M`-core model (simpler, cleaner 1–2 step arithmetic and concise factual Q&A rather than complex multi-step GSM8K chains).

- **Expected impact**
  - Accurate overfitting/forgetting observability and realistic alignment between SFT target complexity and `17.47M` parameter capacity.

- **Verification test**
  - Run a read-only Colab check computing Stage-2 `best_val.pt` loss on Stage-1 `stem_v3_main` validation shards (vs Stage-1 baseline `2.9604`) and plotting smoothed `train` loss from `nexus_20m_sft_run/metrics.jsonl`.

---

## 4. Area 5 Audit: Inference & Decoding Pipeline

### Finding I1 — Train-vs-Inference Prompt Format Mismatch (`"\n\n"` Omitted) and Stage-1 Prefix Mixing

- **Evidence**
  - **Code-verified (`nexus/data/sft.py:91`, `scripts/run_training.py:20-39, 194-209`, `nexus/evaluation/generate.py:47-81`):**
    - Every Q&A training pair in `SFTDataset` formats the prompt with a trailing double newline: `return f"{q}\n\n", a` (`sft.py:91`, asserted by `tests/test_sft_pipeline.py:29-32`).
    - `cmd_evaluate` (`run_training.py:198`) encodes raw strings directly: `prompt_ids = tok.encode(prompt).ids`, **omitting `"\n\n"`**.
    - `QUALITATIVE_PROMPTS` (`run_training.py:20-39`) mixes 6 Stage-1 incomplete sentence-continuation prefixes (`"Photosynthesis is"`, `"A computer network is"`, `"The water cycle"`, `"In mathematics, a prime number"`, `"A simple explanation of gravity:"`, `"An algorithm is"`) with 10 unformatted questions (`"Explain the water cycle."`, `"Solve for x: 2x + 5 = 15."`, etc.).
    - Neither `generate_tokens` (`generate.py:47-81`) nor any inference helper formats/validates SFT prompts, and empty-prompt fallback (`generate.py:56, 80`; `run_training.py:195`) uses `fallback_start_id = eos_id` (`3`) because `<|bos|>` (`2`) was never used in Stage-1 or Stage-2 training.
  - **Drive-gated uncertainty:** Exact completion strings emitted by `nexus_20m_sft_run/checkpoints/best_val.pt` with vs without `"\n\n"` (and ByteLevel BPE seam differences around `\n\n` in `tokenizer.json`) require running read-only inference on Drive.

- **Root cause or uncertainty**
  - During SFT, the model was exclusively conditioned on `f"{q}\n\n"` to transition from question-reading mode to answer-generation mode (and only `"\n\n"` separated `prompt_ids` from `resp_ids`, where `targets` switched from `-100` to active loss). Passing raw prompts without `"\n\n"` leaves the model inside the unmasked prompt regime, encouraging it to continue/rephrase the question or drift into `stem_replay`-style prose rather than emitting an answer.

- **Severity**
  - **Critical** — directly causes off-format continuation, weak instruction following, and topic drift at inference time even when SFT `val_loss` (which always sees `"\n\n"` in teacher-forced inputs) looks strong.

- **Recommended fix**
  - Add a shared `format_sft_prompt(question: str) -> str` helper used identically in `sft.py` curation/training and `cmd_evaluate` / inference wrappers (or introduce explicit chat/turn tokens in Stage-3, updating `tests/test_sft_pipeline.py:29-32` accordingly), and separate Stage-1 continuation probes from SFT instruction-following prompts.

- **Expected impact**
  - Immediately aligns inference conditioning with SFT training boundaries, reducing prompt-continuation drift on the 10 Q&A prompts.

- **Verification test**
  - Run a read-only Colab inference comparison on `nexus_20m_sft_run/checkpoints/best_val.pt` across all 16 `QUALITATIVE_PROMPTS` with `prompt` vs `f"{prompt}\n\n"` (and greedy `temperature=0.0`), inspecting exact `generated_token_count` and whether `<|eos|>` is emitted.

---

### Finding I2 — `_apply_repetition_penalty` Penalizes All Prompt Tokens (`1.15`), Suppressing Numbers, Units, and Key Terms

- **Evidence**
  - **Code-verified (`nexus/evaluation/generate.py:34-43, 88-90`, `notebooks/nexus_colab_training.ipynb:776-777`, `tests/test_generation.py:69-83`):**
    - `generate.py:88-90` passes the full context `idx_cond` (prompt + generated tokens) into `_apply_repetition_penalty(logits[:, -1, :], idx_cond, repetition_penalty)`.
    - `generate.py:40-42` computes `unique_ids = torch.unique(seen_ids)` and modifies logits via `torch.where(vals > 0, vals / penalty, vals * penalty)` (`penalty=1.15` in Colab Cell Group 10).
    - `tests/test_generation.py:69-83` (`test_repetition_penalty_discourages_prompt_tokens`) explicitly locks this behavior (`generate_tokens(model, [5], ..., repetition_penalty=2.0)` flips prediction away from prompt token `5`).
  - **Read-only synthetic probe output (`REP_PEN_PROBE`):**
    - Given `logits = [[5.0, 4.5, -2.0, 3.0]]` and `seen_ids = [[0, 2, 0]]` (prompt containing token `0` and `2`), `_apply_repetition_penalty(..., 1.15)` produces `[[4.3478, 4.5, -2.30, 3.0]]` — immediately flipping argmax from token `0` (`5.0`) to token `1` (`4.5`) **before any token is generated**.

- **Root cause or uncertainty**
  - Applying repetition penalty indiscriminately to `idx_cond` (including prompt tokens, and across the entire window without excluding digits/operators/short function words or distinguishing prompt vs completion) directly suppresses legitimate reuse of essential prompt entities (`"water"`, `"cycle"`, `"DNA"`, `"cells"`, `"RAM"`, `"storage"`, `"binary"`, `"search"`), units (`"km"`, `"hour"`), variables (`"x"`), and multi-use digits (`"2"`, `"5"`, `"1"`, `"6"`, `"0"`) needed for step-by-step math and grounded definitions — pushing the sampler toward off-topic synonyms and arithmetic errors.
  - Exact token-level shifts on the 16 Colab outputs require running Drive checkpoint inference with `repetition_penalty=1.0` vs `1.15`.

- **Severity**
  - **High** — actively degrades factual grounding and math accuracy on prompts that require restating prompt concepts, variables, or digits.

- **Recommended fix**
  - Scope repetition penalty to **generated tokens only** (`idx_cond[:, prompt_len:]` or a sliding recent window of generated tokens, excluding punctuation/digits or keeping a mild `1.05–1.10` window penalty), and evaluate `repetition_penalty=1.0` as a baseline. Update `tests/test_generation.py:69-83` if prompt-token penalization is removed by design.

- **Expected impact**
  - Restores ability to restate question terms, units, variables, and intermediate digits accurately in math and STEM explanations.

- **Verification test**
  - Run read-only inference on `best_val.pt` comparing `repetition_penalty=1.0` vs `1.15` (and generated-only penalty) at `temperature=0.0` on prompts 10–15 (GCD `12` and `18`, `2x + 5 = 15`, `60 km/h * 2.5 h`, `RAM vs storage`, `binary search`).

---

### Finding I3 — Single Stochastic Decode (`T=0.6`, `top_k=25`, Reused `seed=42`) Without Greedy Baseline and `max_new_tokens=96` Cutoff

- **Evidence**
  - **Code-verified (`notebooks/nexus_colab_training.ipynb:712, 770-778`, `scripts/run_training.py:199-209`, `nexus/evaluation/generate.py:92-105`):**
    - Colab Cell Group 10 sets `EVAL_MAX_NEW = 96` (`notebook:712`) and invokes `run_training.py evaluate` with `--temperature 0.6 --top-k 25 --repetition-penalty 1.15` (and default `--seed 42`, `run_training.py:272`).
    - `cmd_evaluate` passes `seed=args.seed` identically into every iteration of `for prompt in QUALITATIVE_PROMPTS:` (`run_training.py:197-209`) and performs **no** greedy (`temperature=0.0`) decode.
    - In `SFTDataset` / `extract_qa_pair` (`sft.py:48`), training responses extend up to `1,400` characters (`~250–400` BPE tokens), yet inference stops after `96` tokens (`EVAL_MAX_NEW = 96`).
  - **Drive-gated uncertainty:** Whether individual Colab completions among the 16 prompts terminated early via `<|eos|>` or were cut off mid-answer at `96` tokens is unobserved because `ORIGINAL_REQUEST.md:50` omits the full completion strings and `generated_token_count` values.

- **Root cause or uncertainty**
  - Sampling at `temperature=0.6, top_k=25` without a deterministic `temperature=0.0` baseline mixes model calibration deficits with sampling noise (making factual/math failures harder to diagnose), while `max_new_tokens=96` structurally truncates multi-step GSM8K reasoning and longer explanations.

- **Severity**
  - **Medium** — prevents separating greedy model capability from sampling variance and clips legitimate multi-step answers short.

- **Recommended fix**
  - Always include a `temperature=0.0, repetition_penalty=1.0` greedy baseline alongside sampled decodes in `cmd_evaluate`, raise `max_new_tokens` for SFT evaluation (e.g., `192–256` tokens, well within `512` context), and derive per-prompt seeds (`seed + i`) when sampling multiple prompts.

- **Expected impact**
  - Cleanly isolates model errors from stochasticity and eliminates artificial `96`-token truncation on multi-step solutions.

- **Verification test**
  - Run read-only Colab evaluation with `temperature=0.0, repetition_penalty=1.0, max_new_tokens=256` vs `temperature=0.6, top_k=25, repetition_penalty=1.15, max_new_tokens=96` and log `generated_token_count` + `stopped_by_eos` per prompt.

---

### Finding I4 — Fragile EOS-Only Stopping Criterion (and Non-Triggering Context Window Slide on Colab Prompts)

- **Evidence**
  - **Code-verified (`nexus/evaluation/generate.py:81, 86, 107-108`, `scripts/run_training.py:213`, `nexus/model/embeddings.py:35-44`):**
    - Stopping inside `generate_tokens` relies exclusively on `if eos_token_id is not None and token_id == eos_token_id: break` (`generate.py:107-108`) or hitting `max_new_tokens`.
    - `run_training.py:213` decodes completions using `tok.decode(gen_ids, skip_special_tokens=True)`, stripping `<|eos|>` from printed strings without recording a `stopped_by_eos` boolean in the report (`run_training.py:210-217`).
    - **Explicit boundary check on `idx[:, -context_length:]` (`generate.py:86`):** `context_length` is `512` (`configs/model_nexus_20m.yaml:5`). All 16 `QUALITATIVE_PROMPTS` (`run_training.py:22-38`) are `3–17` words (`<= ~30` tokens), and `max_new_tokens=96` (`notebook:712`). Thus total sequence length during Colab evaluation never exceeds `~130 << 512`, proving **`idx[:, -context_length:]` sliding NEVER triggered** during the 16-prompt Colab evaluation. (Note: if future interactive sessions exceed `512` tokens, `idx[:, -context_length:]` will drop early prompt tokens and shift learned absolute `position_embedding` indices `[0..511]` in `embeddings.py:40-43`.)
  - **Drive-gated uncertainty:** Exact `<|eos|>` emission rates and `generated_token_count` across the 16 Colab samples require reading `nexus_20m_sft_run/eval_report.json` on Drive.

- **Root cause or uncertainty**
  - Relying solely on `<|eos|>` when `<|eos|>` supervision was simultaneously stripped from long SFT targets (Finding T1) and placed at arbitrary mid-sentence cutoffs on `stem_replay` (Finding T2) leaves stop-token logit calibration weak/erratic, producing either unstopped looping until `max_new_tokens` or premature stops. Meanwhile, `skip_special_tokens=True` conceals whether `<|eos|>` fired.

- **Severity**
  - **High** — explains unstopped semantic repetition/rambling at generation time (while ruling out context-window wraparound on the 16 Colab prompts).

- **Recommended fix**
  - Fix `<|eos|>` training supervision (Findings T1 & T2), record `stopped_by_eos: (len(gen_ids) > 0 and gen_ids[-1] == eos_token_id)` explicitly in `cmd_evaluate` reports (`run_training.py:210-217`), and add an optional n-gram repeat/loop guard only as a diagnostic safety fallback (never masking underlying EOS calibration bugs).

- **Expected impact**
  - Restores reliable `<|eos|>` termination and provides direct visibility into stop-token behavior during evaluation.

- **Verification test**
  - Inspect `nexus_20m_sft_run/eval_report.json` on Drive (or re-run read-only `cmd_evaluate` logging `gen_ids[-1] == eos_id`) to record the exact `stopped_by_eos` rate across the 16 prompts.

---

## 5. Summary of Read-Only Probes Executed Locally

All local checks executed read-only via `.venv\Scripts\python.exe -c "..."` (zero files modified):
1. **`NEXUS-20M` Parameter Breakdown:** `17,465,088` total (`3,072,000` tied token/LM-head + `196,608` pos_emb = `3,268,608` embeddings; `14,195,712` core transformer blocks + `768` `ln_final` = `14,196,480`).
2. **`SFTDataset` Synthetic Edge Cases:** Confirmed prompt right-truncation (`>497`), silent `<|eos|>` removal (`>513`), boundary preservation (`==513`), `prompt_len=1` masking, and `prompt_len=0` (`stem_replay`) first-token shift + `<|eos|>` loss.
3. **`CausalSelfAttention` Padding Isolation:** Confirmed `valid_pos_diff = 0.00e+00` when trailing pad tokens change from `0` to `99`, while pad positions compute unused hidden states (`pad_pos_diff = 1.2845`) ignored via `-100` in `F.cross_entropy`.
4. **`_apply_repetition_penalty` Synthetic Check:** Confirmed `penalty=1.15` reduces positive prompt-token logits (`5.0 -> 4.3478`), reversing top-token preference (`4.3478 < 4.5`) before any new token is generated.
