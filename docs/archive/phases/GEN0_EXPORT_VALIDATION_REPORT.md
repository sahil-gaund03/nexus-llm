# NEXUS Gen-0 v0.1 — Phase 0 & Phase 1 Export Validation Report

**Status:** **STOP GATE 1 REACHED** — `fp32` ONNX export validation complete. Passing Phase 1 does **not** automatically authorize Phase 2 (browser app implementation), quantization (`fp16`/`int8`), KV caching, WebGPU, Hugging Face upload, Cloudflare deployment, or Git commits.

**Provisional candidate (export validation only):** `Exp-1b` (`nexus-20m`, `17,465,088` parameters)

---

## 1. Phase 0 — Environment & Live Header Probe Findings

- **Local Python runtime:** `torch 2.6.0+cpu`, `tokenizers 0.22.2`, `numpy 2.4.6`; ephemeral export tools via `uv run --no-sync --with onnx --with onnxruntime`: `onnx 1.24.0`, `onnxruntime 1.32.0` (`pyproject.toml`, `uv.lock`, and `.venv` unchanged).
- **Verified read-only source artifacts:**
  - `Exp-1b` `best_val.pt` (`211,819,211` bytes): `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872` (**exact match**).
  - `tokenizer.json` (`539,594` bytes): `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` (**exact match**).
- **`onnxruntime-web` npm metadata:** latest `version = 1.31.1`, total unpacked package size `150,622,959` bytes (~`143.6 MiB` across all files/backends; individual `.wasm` binary sizes must be measured during Phase 2 against Cloudflare Pages `25 MiB` per-file cap).
- **Live Hugging Face Hub redirect & header probe (`Origin: https://example.pages.dev`, `openai-community/gpt2` public files):**
  - `onnx/decoder_model.onnx` -> `302 Found` to **`https://us.aws.cdn.hf.co/xet-bridge-us/...`** (`200 OK`, `access-control-allow-origin: *`, `access-control-expose-headers: *`, `content-length` present, `accept-ranges: bytes`, **no `Cross-Origin-Resource-Policy` header**).
  - `tokenizer.json` -> `307 Temporary Redirect` to `/api/resolve-cache/...` on `huggingface.co` (`200 OK`, `Access-Control-Allow-Origin: https://example.pages.dev`, `Content-Length` present, **no `Cross-Origin-Resource-Policy` header**).
  - **Finding:** Draft CSP `connect-src` must be updated to include actual verified CDN redirect origins (e.g., `us.aws.cdn.hf.co` / regional Xet hosts observed on the real NEXUS repo after upload). Because neither `huggingface.co` nor `us.aws.cdn.hf.co` returned `CORP: cross-origin`, `COEP: require-corp` multi-threading (`SharedArrayBuffer`) cannot be assumed compatible — **single-threaded SIMD WASM (`numThreads = 1`)** remains the right initial baseline.

---

## 2. Phase 1 — `fp32` ONNX Export & Artifact Integrity

Exported read-only from `Exp-1b` `best_val.pt` into scratch directory (outside Git repo) using [nexus/export/export_onnx.py](../../../nexus/export/export_onnx.py) (`opset_version=17`, stateless `kv_cache=False`, dynamic `[batch_size, seq_len]` `input_ids`):

| Artifact | Bytes | Size (MiB) | SHA-256 | Notes |
| :--- | ---: | ---: | :--- | :--- |
| `model_fp32.onnx` | `82,515,843` | `78.69` | `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6` | Single file (`external_data_files: []`); `onnx.checker.check_model(full_check=True)` passed |
| `tokenizer.json` | `539,594` | `0.51` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | Verified matching checkpoint payload |

- **Why `82.52 MB` instead of `~69.86 MB` theoretical tied floor:** Legacy TorchScript export with `do_constant_folding=True` saved **both** `model.embeddings.token_embedding.weight` (`[8000, 384]`, `12,288,000` bytes) **and** a pre-transposed copy `onnx::MatMul_1089` (`[384, 8000]`, `12,288,000` bytes), giving `total_init_bytes = 82,410,496` (`+12.29 MB` duplication). Resolving weight duplication or testing `fp16`/`int8` requires separate approval after browser measurements.
- **Export warnings observed (harmless, dynamic shapes validated):** Two `TracerWarning` messages on runtime shape-guard assertions in `nexus/model/embeddings.py:35` (`seq_len > self.context_length`) and `nexus/model/attention.py:42` (`d_model != self.d_model`).
- **Unit test:** `pytest tests/test_export_parity.py` passed (`1 passed`); `ruff check` passed (`All checks passed!`).

---

## 3. PyTorch vs. ONNX Runtime (`fp32`) Numerical Parity

Validated via [nexus/export/validate_export.py](../../../nexus/export/validate_export.py) (`onnxruntime 1.32.0`, `CPUExecutionProvider`, `intra_op_num_threads=1`). Proposed target `max_abs_diff <= 1e-4` was **met on every tested sequence length** (`max_abs_diff_overall = 3.8147e-05`):

| `seq_len` (`B=1`) | `max_abs_diff` | `mean_abs_diff` | `p99_abs_diff` | `top1_argmax_match_rate` | `<= 1e-4` Target |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `8.1062e-06` | `1.9804e-06` | `5.4836e-06` | `1.0000` | PASS |
| `16` | `2.0981e-05` | `2.4105e-06` | `1.1444e-05` | `1.0000` | PASS |
| `128` | `3.1471e-05` | `2.2821e-06` | `1.0490e-05` | `1.0000` | PASS |
| `512` | `3.8147e-05` | `2.4749e-06` | `1.0490e-05` | `1.0000` | PASS |

### End-to-End Greedy Autoregressive Sequence Agreement (`T=0.0`, `penalty_scope="generated"`, `max_new_tokens=192`)

**`8 / 8` exact token-for-token matches** (`first_divergence_step: null` on all 8 runs):

| Item | `rep_penalty` | Exact Match | Length (PT / ORT) | EOS Stopped | Local CPU ORT Time (`1` thread) | Local CPU ORT tok/s* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `math_01` | `1.0` | YES | `164` / `164` | Yes | `13.26s` | `12.37` |
| `sci_05` | `1.0` | YES | `192` / `192` | No | `15.96s` | `12.03` |
| `cs_04` | `1.0` | YES | `172` / `172` | Yes | `15.22s` | `11.30` |
| `gk_05` | `1.0` | YES | `192` / `192` | No | `16.38s` | `11.72` |
| `math_01` | `1.12` | YES | `171` / `171` | Yes | `13.60s` | `12.58` |
| `sci_05` | `1.12` | YES | `192` / `192` | No | `15.90s` | `12.07` |
| `cs_04` | `1.12` | YES | `192` / `192` | No | `18.58s` | `10.33` |
| `gk_05` | `1.12` | YES | `161` / `161` | Yes | `11.68s` | `13.79` |

*\*Native Windows Python `onnxruntime` CPU measurement — **not** browser WASM latency. Browser TTFT, tokens/sec, and peak memory remain unmeasured until Phase 2/5.*

### Golden Tokenizer Vectors Generated
- `tokenizer_golden_vectors.json`: **`45` encode/decode cases** + **`3` SFT seam-pair checks** + **incremental multi-byte UTF-8 streaming prefix checks** (`π`, `²`, `→`, `€`, `🚀`) generated from `tokenizers==0.22.2`.

---

## 4. Candidate Sampling Comparison (`Exp-1b`, `stage6a_v2` Mode A, `27` Items, Python)

Evaluated identically with `max_new_tokens=192`, `penalty_scope="generated"`, `seed=42+idx` (greedy run reproduced Drive `Exp-1b` summary exactly):

| Metric (`Mode A`, `n=27`) | Benchmarked Greedy (`T=0.0, rep=1.12`) | Candidate Sampling (`T=0.6, top_k=25, rep=1.12`) | Delta |
| :--- | :---: | :---: | :---: |
| `correctness` | **`0.1636`** | `0.1543` | `-0.0093` |
| `relevance` | `0.3210` | **`0.3704`** | `+0.0494` |
| `surface_fluency` | `0.4878` | **`0.7706`** | `+0.2828` |
| `coherence` | `0.4035` | **`0.5876`** | `+0.1841` |
| **`repeat_4gram`** | `0.4799` | **`0.1476`** | **`-0.3323` (`-69.2%`)** |
| **`loop_rate`** | `0.7778` | **`0.1481`** | **`-0.6297` (`-81.0%`)** |
| `off_topic_fluency_rate` | **`0.1481`** | `0.3333` | `+0.1852` (worse) |
| `instruction_adherence` | `0.3911` | **`0.5639`** | `+0.1728` |
| `eos_completion_rate` | `0.3704` | `0.3704` | `0.0000` |
| `exact_match_hardened` (`5` math) / `instr_exact` (`3`) | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `0.0000` |
| Domain `correctness`: `science` / `cs` / `math` / `gk` / `inst` | **`0.3611`** / `0.1000` / `0.2083` / `0.1000` / `0.0000` | `0.1945` / **`0.2000`** / **`0.2500`** / `0.1000` / `0.0000` | Mixed |

- **Trade-off takeaway:** `(T=0.6, top_k=25, rep=1.12)` breaks verbatim greedy loops dramatically (`cs_03`: `rep4 0.963 -> 0.1693`, `math_01`: `0.2679 -> 0.0899`), boosting fluency, coherence, CS, and math concept scores — **but** shifts failures toward fluent off-topic hallucinations (`off_topic_fluency_rate 0.1481 -> 0.3333`, e.g., `sci_01` describing the water cycle as `"average temperature... 3.5 degrees Celsius"`), lowers `science` (`0.3611 -> 0.1945`), and leaves `exact_match` at `0/5` and `eos` flat at `0.3704`.

---

## 5. Stop Gate 1 Decisions Required Before Phase 2

1. **Gate 2 — Browser application implementation approval:** Authorize starting Phase 2 (`web/` tokenizer parity spike + single-threaded SIMD WASM worker against `model_fp32.onnx` `248ec106...`)?
2. **Default sampling choice for UI:** Choose `(T=0.6, top_k=25, rep=1.12)` (dramatically fewer loops, more fluent hallucinations) vs `(T=0.0, rep=1.12)` (deterministic, higher science score, heavy looping)?
3. **Deferral confirmation:** Confirm `fp32` (`82.52 MB`) untied graph stays unmodified for Phase 2 browser latency/memory measurement before deciding separately on weight-tie deduplication (`-12.29 MB`), `fp16`/`int8` quantization, KV cache, or WebGPU.
