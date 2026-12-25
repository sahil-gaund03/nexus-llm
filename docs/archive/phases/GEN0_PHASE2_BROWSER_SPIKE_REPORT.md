# NEXUS Gen-0 v0.1 — Phase 2 Browser Inference Spike Report

**Status:** **PHASE 2 COMPLETE — STOP GATE ACTIVE.** Awaiting explicit approval before Phase 3 (Next.js chat UI & routes) or any optimization work (`fp16`/`int8`, weight deduplication, KV cache, WebGPU).

**Artifact tested (unchanged `fp32` graph):** `model_fp32.onnx` (`82,515,843` bytes, SHA-256 `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6`), `tokenizer.json` (`539,594` bytes, SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`).

**Runtime baseline:** Google Chrome `159.0.8154.58` (desktop, headless Windows), `onnxruntime-web@1.31.1`, **single-threaded SIMD WASM (`numThreads=1`, `simd=true`)** inside a dedicated Web Worker (`web/dist/worker.js` = `126.0 kB`).

---

## 1. Bundle & `.wasm` File Size Audit (vs Cloudflare Pages `25 MiB` Limit)

| File (`onnxruntime-web@1.31.1`) | Bytes | Size (MiB) | `< 25 MiB` Cap |
| :--- | ---: | ---: | :---: |
| **`ort-wasm-simd-threaded.wasm`** *(used by baseline)* | `14,848,852` | `14.16` | **PASS** |
| **`ort-wasm-simd-threaded.mjs`** *(used by baseline)* | `24,738` | `0.02` | **PASS** |
| `ort-wasm-simd-threaded.jspi.wasm` *(unused)* | `17,920,659` | `17.09` | PASS |
| `ort-wasm-simd-threaded.asyncify.wasm` *(unused)* | `28,747,738` | `27.42` | **OVER** |
| `ort-wasm-simd-threaded.jsep.wasm` *(unused)* | `29,520,971` | `28.15` | **OVER** |

- Bundled worker (`web/dist/worker.js`) = `126.0 kB` (custom TS tokenizer adds minimal footprint vs shipping a heavy WASM tokenizer binary).
- `npm install` reported `1 low severity vulnerability` in the minimal 23-package dependency tree (review during Phase 5 `npm audit --omit=dev`).

---

## 2. Tokenizer Parity Test (`tokenizers==0.22.2` vs Browser TS)

- Implementation: [web/src/inference/tokenizer.ts](../../../web/src/inference/tokenizer.ts) (ByteLevel BPE, `add_prefix_space=false`, `use_regex=true`, GPT-2 regex, special tokens `0..3`, streaming UTF-8 decoding).
- Test: `node --test web/tests/tokenizer_parity.test.ts` — **`2 / 2` PASS (`100%` exact ID & decode match)**:
  - All `45` golden vectors (`decode(keep_special=true)` and `decode(skip_special=true)`).
  - All `3` SFT seam-pair cases (`Question: <q>\nAnswer:` + leading-space response).
  - All incremental partial multi-byte UTF-8 streaming prefixes (`π`, `²`, `→`, `€`, `🚀`).
  - Single-turn prompt formatter (`web/src/inference/prompt.ts`) enforcing `512 - maxNewTokens` without silent truncation.

---

## 3. End-to-End Desktop Chrome Verification Results

Full test script: [web/scripts/run-browser-spike.mjs](../../../web/scripts/run-browser-spike.mjs); raw JSON saved to scratch `phase2_browser_spike_results.json`.

| Test | Result | Evidence |
| :--- | :---: | :--- |
| **Zero homepage preload** | **PASS** | `artifactRequestsOnHomeLoad = 0` |
| **Tampered SHA-256 rejection** | **PASS** | Flipped 1 byte in memory -> `SHA-256 mismatch` (`got 573289a3...`), `refusedInit = true` (`INITIALIZING` never entered), cache NOT populated |
| **Cold load & WebCrypto verify** | **PASS** | Localhost download `311.3 ms`, SHA-256 verify `497.6 ms`, `wasm-simd-1thread` init `2,885.7 ms`, `modelSha256` exact match (`tokenizer` hit cache from prior test after verification) |
| **Cache-hit reload & re-verify** | **PASS** | Reload -> `newArtifactNetworkRequests = 0`, `modelCacheHit = true`, `tokenizerCacheHit = true`, SHA-256 re-verified (`847.1 ms`) before ORT init (`1,535.8 ms`) |
| **Greedy parity (`T=0.0, rep=1.0 & 1.12`)** | **PASS (`8/8`)** | Exact prompt ID & generated token ID match (`firstDivergenceStep = null`) across all 8 runs (`math_01`, `sci_05`, `cs_04`, `gk_05` × 2) |
| **Oversized prompt budget guard** | **PASS** | `1,207` tokens rejected cleanly (`exceeding budget 320`), zero silent truncation |
| **Between-step cancellation** | **PASS (fixed)** | Initial run revealed bug (see Section 4); after 1-line `setTimeout(0)` macrotask yield fix in `worker.ts`, cancel at token `3` stopped at token `4` (`stopReason = "cancelled"`, `387 ms`), and subsequent `math_01` run matched exact `16/16` reference IDs |
| **20-turn JS heap & single-turn isolation** | **PASS** | Turn 20 output matched Turn 1 verbatim; main-thread `performance.memory.usedJSHeapSize`: `2.43 MB` (T1) -> `2.51` (T5) -> `2.62` (T10) -> `2.73` (T15) -> `2.50 MB` (T20) *(note: Chrome `performance.memory` measures renderer JS heap only, NOT total Web Worker WASM linear memory / OS RSS)* |

---

## 4. Real Bug Caught & Fixed During Phase 2

- **Defect:** On the first Chrome run, sending `cancelGenerate` after token `3` did **not** halt generation (`seenTokensBeforeStop = 174`, `stopReason = "eos"`). Single-threaded `onnxruntime-web/wasm` resolved `await session.run(...)` inside a microtask queue before the worker's `onmessage` macrotask could drain `cancelGenerate`.
- **Fix:** Added a 1-line macrotask yield (`if (step > 0) await new Promise<void>((r) => setTimeout(r, 0));`) in [web/src/inference/worker.ts](../../../web/src/inference/worker.ts) before checking `genCancelled`.
- **Re-verification:** Targeted Chrome re-test stopped cleanly at token `4` (`stopReason: "cancelled"`, `387 ms`, waiting only for the single in-flight ONNX op) and passed exact `16/16` recovery parity on `math_01`.

---

## 5. Measured Desktop Browser Latency & Stateless Scaling (`Chrome 159`, `wasm-simd-1thread`)

### 5.1 Greedy Parity Runs (`max_new_tokens=192`, `T=0.0`, Validation Baseline)

| Item | `rep` | Match | Len | Stop | TTFT (ms) | Total (s) | tok/s | Step Min (ms) | Step Median (ms) | Step Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `math_01` | `1.0` | YES | `164` | `eos` | `696` | `52.33` | `3.13` | `64.4` | `302.9` | `725.8` |
| `sci_05` | `1.0` | YES | `192` | `max_tokens` | `45` | `64.24` | `2.99` | `44.1` | `334.8` | `661.5` |
| `cs_04` | `1.0` | YES | `172` | `eos` | `98` | `64.30` | `2.68` | `98.2` | `383.2` | `797.3` |
| `gk_05` | `1.0` | YES | `192` | `max_tokens` | `51` | `66.97` | `2.87` | `50.8` | `342.5` | `1,009.5` |
| `math_01` | `1.12` | YES | `171` | `eos` | `65` | `55.51` | `3.08` | `65.1` | `323.1` | `595.5` |
| `sci_05` | `1.12` | YES | `192` | `max_tokens` | `42` | `65.84` | `2.92` | `41.6` | `328.5` | `897.2` |
| `cs_04` | `1.12` | YES | `192` | `max_tokens` | `110` | `77.31` | `2.48` | `102.8` | `386.8` | `1,057.0` |
| `gk_05` | `1.12` | YES | `161` | `eos` | `52` | `47.70` | `3.38` | `51.9` | `291.8` | `687.1` |

### 5.2 Response Length Snapshots (`math_01`, `T=0.0, rep=1.12`)

| Preset | Generated | Stop | TTFT (ms) | Total (s) | tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Short (`64`)** | `64` | `max_tokens` | `65` | **`10.74`** | **`5.96`** |
| **Medium (`128`)** | `128` | `max_tokens` | `57` | **`32.00`** | **`4.00`** |
| **Long (`192`)** | `171` | `eos` | `57` | **`56.48`** | **`3.03`** |

---

## 6. Key Engineering Evidence & Unresolved Limitations

1. **Quadratic stateless cost confirmed directly in browser:** First token is fast (`42–110 ms` after warmup), while step latency climbs `~10×–20×` (`42 ms -> 596–1,057 ms`), causing `128` tokens to take `~32s` and `171–192` tokens to take `~48–77s` on desktop single-threaded SIMD WASM (`2.48–3.38 tok/s`). Adding **KV caching** (separate approval!) would be the single largest UX speedup, much larger than quantization alone.
2. **Download size & mobile untested:** `model_fp32.onnx` is `82.52 MB` (`+12.29 MB` untied `lm_head` duplicate); mobile browser memory/OOM/speed, Firefox desktop, and live Hugging Face CDN download timing were **not** tested in Phase 2.
3. **Peak WASM linear memory unmeasured:** `performance.memory` tracks only main-thread JS heap (`2.43–2.73 MB`). Total Web Worker WASM RSS must be measured via Chrome Task Manager / CDP `Memory.getDOMCounters` or `measureUserAgentSpecificMemory` (requires cross-origin isolation) in Phase 5.
4. **Default sampling still unlocked:** `(T=0.0, rep=1.12)` remained the validation baseline; final user-facing sampling choice (`T=0.0` vs `T=0.6, top_k=25, rep=1.12`) remains open.

---

## 7. Stop Gate — Decisions Required Before Phase 3

No Phase 3 UI work (`Next.js`, `/`, `/playground`, `/research`, `/benchmarks`, etc.), optimization, upload, deployment, or Git commit has started. Please explicitly approve:
1. **Whether to proceed directly to Phase 3** using the verified stateless `fp32` `wasm-simd-1thread` engine (`~10.7s` for 64 tok, `~32s` for 128 tok, `~56s` for 171 tok on desktop Chrome), **OR** separately approve an optimization spike first (e.g., KV cache / weight-tie dedup / `fp16`/`int8` quantization).
2. **Default user-facing sampling preset** (`T=0.0, rep=1.12` vs `T=0.6, top_k=25, rep=1.12`).
