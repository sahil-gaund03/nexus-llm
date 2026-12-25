# NEXUS Gen-0 v0.1 — Phase 2B KV-Cache Feasibility Spike Report

**Status:** **PHASE 2B COMPLETE — STOP GATE ACTIVE.** Strong **PASS** on all acceptance criteria. Validated stateless baseline (`model_fp32.onnx`, `248ec106...`) remains untouched; awaiting explicit approval before promoting KV caching or starting Phase 3.

**Recommendation:** **Proceed with KV caching** for Gen-0 browser inference (`17.5×–23.7×` faster desktop Chrome WASM throughput on `161–192`-token runs, `0.0` prefill diff vs stateless ONNX, `8/8` exact greedy token parity, `306 KB` smaller ONNX file, and clean `83 ms` cancellation). Keep weight-tie dedup, `fp16`/`int8` quantization, and WebGPU separately deferred.

---

## 1. Architecture Feasibility Findings

`NexusTransformer` (`nexus/model/`, `8` layers, `6` heads, `d_model=384`, `head_dim=64`, `vocab_size=8000`, `context_length=512`, learned absolute positional embeddings, explicit QKV/MatMul/Softmax) supports a **single unified prefill/decode KV-cache ONNX graph** without altering model architecture or weights:

- **Inputs:** `input_ids` (`int64 [B, T_new]`), `position_ids` (`int64 [B, T_new]` explicit absolute positions in `[0, 511]`), and `16` separate `float32` past tensors (`past_key_0..7`, `past_value_0..7`, shape `[B, 6, T_past, 64]`; `T_past = 0` on prefill).
- **Causal mask:** `k_pos <= q_pos` (`[B, 1, T_new, T_past + T_new]`), unifying prefill (`T_past = 0`, full causal triangle) and decode (`T_new = 1`, attends over all `0..T_past`) in one graph.
- **Outputs:** `logits` (`float32 [B, T_new, 8000]` — decode transfers only `[1, 1, 8000]` = `32 KB` vs up to `16.4 MB` stateless!) and `present_key_0..7` / `present_value_0..7` (`[B, 6, T_past + T_new, 64]`).
- **Max KV-cache tensor size (`B=1, L=8, H=6, D_h=64, T=512, fp32`):** `2 × 8 × 6 × 512 × 64 × 4 B = 12,582,912 B` (**`12.0 MiB`** ceiling).
- **Zero-leak lifecycle:** Every independent request starts with fresh `[1, 6, 0, 64]` empty tensors, swaps `past -> present` while disposing replaced tensors, and disposes remaining tensors in `finally` across success, error, and cancellation.

---

## 2. Experimental Implementation & Artifact Locations

- **Python experimental exporter & parity validator:** [nexus/export/export_onnx_kv_exp.py](../../../nexus/export/export_onnx_kv_exp.py) (`ruff check` passed).
- **Browser experimental worker & spike harness (isolated from stateless baseline):**
  - [web/src/inference/worker_kv_exp.ts](../../../web/src/inference/worker_kv_exp.ts) (`dist/kv/worker_kv.js` = `122.8 kB`, `tsc --noEmit` passed).
  - [web/scripts/build-kv-spike.mjs](../../../web/scripts/build-kv-spike.mjs), [web/spike/index_kv.html](../../../web/spike/index_kv.html), [web/scripts/run-browser-kv-spike.mjs](../../../web/scripts/run-browser-kv-spike.mjs).
- **Scratch artifacts (separate from baseline `gen0_export_exp1b/`):** `C:\Users\sahil\.gemini\antigravity\brain\326f1108-d5dc-42d9-a8d9-a26f16748865\scratch\gen0_export_exp1b_kv\`
  - `model_kv_fp32_exp.onnx`: **`82,209,937` bytes (`78.40 MiB`)**, SHA-256 `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90` (`305,906` bytes smaller than stateless `82,515,843` bytes).
  - `kv_parity_report.json` & `phase2b_browser_kv_results.json`.
- **Untouched stateless baseline confirmed:** `model_fp32.onnx` SHA-256 = `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6` (exact match).

---

## 3. Numerical Parity Results (`PyTorch` vs `Stateless ONNX` vs `KV ONNX`, `opset=17`, `fp32`)

| Prefill `P` | Decode Steps | Prefill Max Diff vs PT | Prefill Max Diff vs Stateless ONNX | Decode Max Diff vs PT | Decode Max Diff vs Stateless ONNX | Top-1 Match (PT / Stateless) | `<= 1e-4` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `4` | `5.72e-06` | **`0.0`** | `1.43e-05` | `7.63e-06` | `1.000` / `1.000` | PASS |
| `16` | `16` | `1.86e-05` | **`0.0`** | `1.84e-05` | `1.14e-05` | `1.000` / `1.000` | PASS |
| `64` | `32` | `1.81e-05` | **`0.0`** | `3.43e-05` | `2.19e-05` | `1.000` / `1.000` | PASS |
| `128` | `32` | `2.86e-05` | **`0.0`** | `2.10e-05` | `1.53e-05` | `1.000` / `1.000` | PASS |
| `320` | `16` | `4.01e-05` | **`0.0`** | `1.79e-05` | `1.24e-05` | `1.000` / `1.000` | PASS |

- **Exact `512` context boundary test (Python ORT):** `total_seq_len = 512`, `last_token_max_abs_diff_vs_pt = 1.62e-05`, `last_token_top1_match = true`.

---

## 4. Greedy-Token Agreement Results (`T=0.0`, `penalty_scope="generated"`, `max_new_tokens=192`)

- **Python ORT KV:** **`8 / 8` exact token matches** (`first_divergence_step: null` on all 8); CPU 1-thread throughput jumped `10.33–13.79` -> **`125.45–140.87 tok/s`** (`72.34 tok/s` outlier on `math_01_rep1.12` `2.36s`, others `1.16–1.53s`).
- **Google Chrome `159.0.8154.58` WASM (`wasm-simd-1thread-kv-exp`):** **`8 / 8` exact prompt + generated token matches** (`firstDivergenceStep: null` on all 8).

---

## 5. Chrome WASM Performance Comparison (Stateless Baseline vs KV Cache)

Measured on identical desktop Google Chrome `159.0.8154.58`, `onnxruntime-web@1.31.1`, single-threaded SIMD WASM:

### 5.1 Load & Initialization
| Metric | Stateless Baseline | KV Cache Spike |
| :--- | :---: | :---: |
| ONNX size (`fp32`) | `82,515,843` B (`78.69 MiB`) | **`82,209,937` B (`78.40 MiB`)** |
| Localhost download | `311.3 ms` | `233.2 ms` |
| WebCrypto SHA-256 verify | `497.6 ms` | `476.9 ms` |
| Cold ORT WASM init | `2,885.7 ms` | **`1,882.2 ms`** |

### 5.2 All 8 Greedy Parity Runs (`max_new_tokens=192`, `T=0.0`)

| Case | Len / Stop | Stateless Total (tok/s) | KV Cache Total (tok/s) | **Measured Speedup** | KV Prefill / Decode Median (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `math_01_rep1.0` | `164` / `eos` | `52.33s` (`3.13`) | **`2.95s` (`55.60`)** | **`17.7×`** | `149` / `11.9` |
| `sci_05_rep1.0` | `192` / `max` | `64.24s` (`2.99`) | **`3.32s` (`57.85`)** | **`19.4×`** | `42` / `11.4` |
| `cs_04_rep1.0` | `172` / `eos` | `64.30s` (`2.68`) | **`2.99s` (`57.48`)** | **`21.5×`** | `105` / `11.2` |
| `gk_05_rep1.0` | `192` / `max` | `66.97s` (`2.87`) | **`3.42s` (`56.22`)** | **`19.6×`** | `86` / `11.9` |
| `math_01_rep1.12` | `171` / `eos` | `55.51s` (`3.08`) | **`2.76s` (`61.93`)** | **`20.1×`** | `61` / `10.8` |
| `sci_05_rep1.12` | `192` / `max` | `65.84s` (`2.92`) | **`3.25s` (`59.15`)** | **`20.3×`** | `43` / `11.5` |
| `cs_04_rep1.12` | `192` / `max` | `77.31s` (`2.48`) | **`3.26s` (`58.82`)** | **`23.7×`** | `98` / `11.5` |
| `gk_05_rep1.12` | `161` / `eos` | `47.70s` (`3.38`) | **`2.72s` (`59.16`)** | **`17.5×`** | `59` / `10.9` |

### 5.3 Response Length Snapshots (`math_01`, `T=0.0, rep=1.12`)

| Preset | Gen Tokens / Stop | Stateless Total (tok/s) | KV Cache Total (tok/s) | **Measured Speedup** |
| :--- | :---: | :---: | :---: | :---: |
| **Short (`64`)** | `64` / `max_tokens` | `10.74s` (`5.96`) | **`0.95s` (`67.62`)** | **`11.4×`** |
| **Medium (`128`)** | `128` / `max_tokens` | `32.00s` (`4.00`) | **`2.02s` (`63.52`)** | **`15.9×`** |
| **Long (`192`)** | `171` / `eos` | `56.48s` (`3.03`) | **`2.75s` (`62.15`)** | **`20.5×`** |

### 5.4 Prompt-Length Sweep & `512` Boundary (Chrome KV Cache, `64` max new tokens)

| Prompt `P` | Generated | Prefill / TTFT (ms) | Total (ms) | tok/s | Decode Median (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `16` | `13` *(early EOS)* | `52` / `52` | `185` | `70.35` | `8.4` |
| `64` | `64` | `193` / `193` | `1,179` | `54.26` | `10.6` |
| `128` | `64` | `387` / `388` | `1,469` | `43.56` | `12.2` |
| `320` | `64` | `1,048` / `1,048` | `2,466` | `25.95` | `16.2` |
| `511` (`+1` boundary) | `1` | — | `1,812` (`ok=true`) | — | — |
| `511` (`+2` overflow) | rejected | — | `generateError` (`ok`) | — | — |

---

## 6. Isolation, Cancellation, EOS & Memory Measurements

- **Cache isolation (`A -> B -> A`):** `a1MatchesRef = true`, `a1EqualsA2 = true`, `bDiffersFromA = true` (**zero leakage** between independent requests).
- **Cancellation & recovery:** Cancel after token `3` stopped cleanly at token `3` (`stopReason = "cancelled"`, `83 ms` total), and subsequent `math_01` run matched exact `16/16` reference token IDs.
- **20-turn JS heap stability (`32` tok each):** `identicalOnTurn20 = true`; `performance.memory.usedJSHeapSize`: `1.83 MB` (T1) -> `1.94` (T5) -> `1.49` (T10) -> `1.63` (T15) -> `1.78 MB` (T20).
- **Memory limitation:** `performance.memory` tracks only main-thread renderer JS heap — total Web Worker WASM linear memory / OS RSS (including `~82 MB` model weights + up to `12 MiB` KV cache + ORT buffers) was **not** directly measured in headless Chrome.

---

## 7. Known Risks & Unresolved Items

1. **Mobile, Firefox & Safari untested:** Desktop Chrome `159` only; iOS Safari / Android Chrome speed, thermal behavior, and peak WASM RSS remain unmeasured.
2. **Download size (`82.21 MB` `fp32`):** Still carries untied `lm_head` duplicate (`+12.29 MB`); weight-tie dedup and `fp16`/`int8` quantization were **not** tested per strict Phase 2B boundaries.
3. **Cache API integration on `worker_kv_exp.ts`:** The isolated KV spike verified SHA-256 on download directly (did not duplicate Cache API wiring from `loader.ts` yet); promoting KV into the production worker should reuse `loadAndVerifyArtifact()` from `web/src/inference/loader.ts`.
4. **Single-worker `load` concurrency mutex & `npm audit`:** Production integration must carry over `isLoading` mutex from `worker.ts` and resolve the `1 low severity` advisory flagged by `npm install`.
5. **Default sampling still open:** `(T=0.0, rep=1.12)` vs `(T=0.6, top_k=25, rep=1.12)` awaits decision.

---

## 8. Recommendation & Stop Gate

**Recommendation:** **Proceed with KV caching (`model_kv_fp32_exp.onnx`, `fe74d3ca...`) as the inference engine candidate for Gen-0 Phase 3**, integrating it cleanly with `loader.ts`'s Cache API + SHA-256 verification and mutex lock. It turns Gen-0 from a sluggish `~56s` demo into a snappy `~2.7s` (`~60 tok/s`) client-side browser experience with zero numerical or greedy-token trade-off. Keep weight-tie dedup, `fp16`/`int8` quantization, and WebGPU separately deferred.

**STOP GATE — Awaiting explicit user approval before promoting KV caching, starting Phase 3 (Next.js UI), or performing any further optimization.**
