# NEXUS Gen-0 v0.1 — Phase 2C KV-Cache Promotion & Integration Validation Report

**Status:** **PHASE 2C COMPLETE — STOP GATE ACTIVE.** KV caching promoted into the canonical Gen-0 inference worker alongside preserved stateless reference/fallback. Zero Next.js/React UI, zero weight dedup, zero quantization, zero WebGPU, zero HF uploads, zero deployments, zero Git commits or pushes.

---

## 1. Files Modified & Created

- **Modified:**
  - [web/src/config/releaseArtifacts.ts](../../../web/src/config/releaseArtifacts.ts) — pinned both `kvModel` (`fe74d3ca...`, default) and `statelessModel` (`248ec106...`, fallback/reference) plus `tokenizer` (`ae748482...`).
  - [web/src/inference/worker.ts](../../../web/src/inference/worker.ts) — promoted unified KV-cache engine (`engineMode: "kv" | "stateless"`, default `"kv"`) reusing `loader.ts`, Cache API, WebCrypto SHA-256 verification before ORT init, `isLoading`/`activeGenId` mutexes, macrotask cancel yield, fresh per-request KV state, and strict `finally` tensor disposal.
  - [web/spike/index.html](../../../web/spike/index.html) — updated minimal test bridge (`window.__nexus`) with `engineMode` & `doubleLoadMutexTest`.
  - [docs/TECHNICAL_ARCHITECTURE.md](../../TECHNICAL_ARCHITECTURE.md) — updated Section 3.2 to document promoted KV default + preserved stateless fallback.
- **Created:**
  - [web/scripts/run-browser-regression.mjs](../../../web/scripts/run-browser-regression.mjs) — full Phase 2C Chrome regression suite.
  - [docs/GEN0_PHASE2C_INTEGRATION_REPORT.md](GEN0_PHASE2C_INTEGRATION_REPORT.md) — this report.
- **Preserved untouched:** `worker_kv_exp.ts`, `export_onnx_kv_exp.py`, `export_onnx.py`, `validate_export.py`, `model_fp32.onnx`, and `model_kv_fp32_exp.onnx`.

---

## 2. Canonical Inference Architecture & Artifact Hashes

- **Worker:** `web/src/inference/worker.ts` (`dist/worker.js` = `132.7 kB` bundled, `ort-wasm-simd-threaded.wasm` = `14.16 MiB` `< 25 MiB` Cloudflare Pages limit).
- **Default mode (`"kv"`):** `wasm-simd-1thread-kv`, `model_kv_fp32_exp.onnx` (`82,209,937` B / `78.40 MiB`), SHA-256 **`fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90`** (verified unchanged on disk).
- **Reference/fallback mode (`"stateless"`):** `wasm-simd-1thread-stateless`, `model_fp32.onnx` (`82,515,843` B / `78.69 MiB`), SHA-256 **`248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6`** (verified unchanged on disk).
- **Tokenizer:** `tokenizer.json` (`539,594` B), SHA-256 **`ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`**.
- **Validation baseline sampling (unlocked for UI):** `(T=0.0, repetition_penalty=1.12, penalty_scope="generated")`.

---

## 3. Verification & Regression Suite Results (`Chrome 159.0.8154.58`)

- **`tsc --noEmit`:** **PASS** (0 errors).
- **`node --test web/tests/tokenizer_parity.test.ts`:** **`2 / 2` PASS** (`100%` golden vectors, seams, special tokens, streaming UTF-8 prefixes, `512`-token budget guard).
- **`node scripts/build-spike.mjs`:** **PASS** (`dist/worker.js` `132.7 kB`).
- **Chrome Regression Suite (`phase2c_regression_results.json`):**

| Check | Result | Measured Evidence |
| :--- | :---: | :--- |
| Zero homepage preload | **PASS** | `artifactRequestsOnHomeLoad = 0` |
| Tampered KV SHA-256 rejection | **PASS** | `SHA-256 mismatch` (`got 341f6550...`), `refusedInit = true`, cache untouched |
| Concurrent double-load mutex | **PASS** | First succeeded (`fe74d3ca...`, `modelCacheHit=false`); duplicate rejected (`"Model load already in progress."`) |
| Cache-hit reload & re-verify | **PASS** | `newNetworkRequests = 0`, `modelCacheHit=true`, `tokenizerCacheHit=true`, `verifyMs=946`, `initMs=3,393` |
| Sequential reload while `READY` | **PASS** | Released prior session cleanly, `modelCacheHit=true`, `initMs=817` |
| Greedy parity (`8` cases, KV) | **PASS (`8/8`)** | Exact prompt & generated ID match (`math_01`, `sci_05`, `cs_04`, `gk_05` × `rep=1.0 & 1.12`) |
| `512` context boundary | **PASS** | `511+1` OK; `511+2` rejected |
| Oversized prompt budget guard | **PASS** | `1,207` tokens rejected cleanly (`exceeding budget 320`), zero silent truncation |
| Cache isolation (`A -> B -> A`) | **PASS** | `a1MatchesRef=true`, `a1EqualsA2=true`, `bDiffersFromA=true` |
| Cancellation & recovery | **PASS** | Cancelled at token `3` (`94 ms`, `stopReason="cancelled"`); post-cancel recovery `16/16` exact match |
| 20-turn JS heap stability | **PASS** | `identicalOnTurn20=true`; `2.52 -> 2.64 -> 2.45 -> 2.60 -> 2.75 MB` |
| Stateless fallback smoke (`248ec106...`) | **PASS** | `provider="wasm-simd-1thread-stateless"`, `exact16Match=true`, `totalMs=2,415` |

### Chrome Performance Regression Table (`KV` Default)
*(Note: Lower raw throughput on early parity cases vs Phase 2B reflected concurrent background CPU load from SHA-256 hashing `165 MB` of ONNX files during `task-2254`; steady post-hash speed returned to `41–56 tok/s`.)*

| Case | Len / Stop | Prefill / TTFT (ms) | Total (ms) | tok/s |
| :--- | :---: | :---: | :---: | :---: |
| `math_01_rep1.0` | `164` / `eos` | `742` / `1,439` | `9,462` | `17.33` |
| `sci_05_rep1.0` | `192` / `max` | `71` / `71` | `4,339` | `44.25` |
| `cs_04_rep1.0` | `172` / `eos` | `260` / `260` | `4,427` | `38.85` |
| `gk_05_rep1.0` | `192` / `max` | `110` / `111` | `5,363` | `35.80` |
| `math_01_rep1.12` | `171` / `eos` | `92` / `92` | `5,293` | `32.31` |
| `sci_05_rep1.12` | `192` / `max` | `64` / `64` | `6,117` | `31.39` |
| `cs_04_rep1.12` | `192` / `max` | `154` / `154` | `8,037` | `23.89` |
| `gk_05_rep1.12` | `161` / `eos` | `116` / `116` | `4,463` | `36.07` |
| **Snapshot Short (`64`)** | `64` / `max` | — | **`1,152`** | **`55.57`** |
| **Snapshot Medium (`128`)** | `128` / `max` | — | **`3,100`** | **`41.29`** |
| **Snapshot Long (`192`)** | `171` / `eos` | — | **`4,054`** | **`42.18`** |

---

## 4. Known Limitations

- Desktop Chrome `159` only; mobile browsers, Firefox, and Safari remain untested.
- `performance.memory` tracks main-thread JS heap only (Worker WASM linear memory / OS RSS not directly exposed in headless Chrome).
- Both ONNX files remain untied `fp32` (`~82.2–82.5 MB`, `+12.29 MB` duplicate `lm_head` transpose); weight dedup and `fp16`/`int8` deferred behind separate approval.
- Live Hugging Face CDN download timing and production-origin CSP/CORS remain Phase 5/6 checks.
- User-facing default sampling preset (`T=0.0, rep=1.12` vs `T=0.6, top_k=25, rep=1.12`) remains unlocked; `1 low severity` npm advisory remains to check in Phase 5.

**STOP GATE — Awaiting explicit user approval before starting Phase 3 (Next.js chat UI & routes).**
