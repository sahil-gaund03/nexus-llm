# NEXUS Gen-0 v0.1 — Release Checklist

**Document status:** Pre-implementation release gate template (all post-Phase-0 boxes unchecked until verified by real runs)

**Primary specification:** [NEXUS_GEN0_PRODUCT_SPEC.md](../NEXUS_GEN0_PRODUCT_SPEC.md)

**Provisional Candidate:** `Exp-1b` (`nexus-20m`, `17,465,088` params)

> **Rule:** Never check a box based on estimation or assumption. Record exact command output, hash, browser/device string, or test report path beside every completed check. **Passing technical tests does not automatically authorize the next stage.**

---

## 1. Checkpoint & Source Integrity (`Gate A`)

- [x] **Stage-1 ancestor hash verified locally:** `/content/drive/MyDrive/nexus-llm-runs/nexus_20m_main_run/checkpoints/best_val.pt` = `13af876abc1089b793c59165e245479fd6c01fd494db11d80ddb8610777545cd` (`global_step=18000`, `17,465,088` params).
- [x] **Provisional `Exp-1b` checkpoint hash verified locally:** `exp1b_curated_sft_run/checkpoints/best_val.pt` (`211,819,211` bytes) = `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872` (`global_step=2000`, `dataset_manifest_hash=abec0b28...`).
- [x] **Tokenizer hash verified locally:** `tokenizer.json` (`539,594` bytes) = `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` (`vocab_size=8000`).
- [ ] **User approval to use Exp-1b as the provisional candidate for export validation.** *(Does NOT authorize shipping, publishing, or deploying; any new training or model experiment is out of scope for Gen-0 v0.1.)*
- [ ] **Model config verified unchanged:** `configs/model_nexus_20m.yaml` (`8L, 6H, 384D, 1536 FFN, 512 ctx, 8000 vocab, weight_tying=true`).
- [ ] **Dataset licensing & attribution verified (currently PENDING):** Do **not** assert blanket licenses. Verify exact upstream licenses, versions/snapshots, attribution requirements, and redistribution terms for every dataset actually used in Stage-1 and `Exp-1b` (`OpenStax`/`KhanAcademy`/`Cosmopedia`, `FineWeb-Edu` / Common Crawl terms, `SmolTalk`, `GSM8K`, and `Simple Wikipedia` if referenced) before publishing model weights or docs.

## 2. Tokenizer Parity (`Gate B`)

- [ ] **Tokenizer implementation selected & verified (custom or third-party):** `ByteLevel(add_prefix_space=false, use_regex=true)`, `unk_token="<|unk|>"`, special IDs (`0..3`).
- [ ] **100% golden parity test pass (`tokenizers==0.22.2` vs chosen browser tokenizer):**
  - [ ] Exact `"Question: <q>\nAnswer:"` + `" "` seam parity.
  - [ ] Multi-digit numbers (`12`, `18`, `60`, `2.5`, `150`, `12345`).
  - [ ] Newlines (`\n`, `\n\n`), contractions, punctuation, whitespace-only, empty string `""`.
  - [ ] Multi-byte UTF-8 (`π`, `²`, `→`, emoji), incremental streaming decode across partial multi-byte sequences, and `<|eos|>` (`3`) decoding.
- [ ] **Single-turn prompt & token budget parity:** Browser sends ONLY current `Question: <q>\nAnswer:` (no prior turns), and token count matches `len(tok.encode(prompt).ids)` before rejecting oversized prompts.

## 3. ONNX Export Validation (`Gate A/B`)

- [ ] **Exported cleanly without custom ops (`nexus/export/export_onnx.py`):** Verified `onnx.checker.check_model` passes with opset `>= 17`.
- [ ] **Dynamic sequence length tested:** Passes inference for `T = 1`, `T = 16`, `T = 128`, `T = 512` (batch `B = 1`).
- [ ] **Weight tying verified:** Output projection logits match tied `lm_head` weights in PyTorch.
- [ ] **Exact ONNX artifact byte size measured & recorded:**
  - [ ] `fp32` ONNX bytes measured (and every external weight/data `.onnx_data` file recorded if split).
  - [ ] `fp16` / `int8` quantization deferred until `fp32` parity passes AND separate explicit approval is granted.
- [ ] **Expected SHA-256 hashes pinned in trusted app release config:** `onnx_sha256`, **every external ONNX weight/data file SHA-256** (if any), `tokenizer_sha256`, and `model_config_sha256` compiled into `web/src/config/releaseArtifacts.ts` (remote `artifacts_manifest.json` treated as informational only, never sole trust anchor).

## 4. Python / ONNX Numerical Parity (`Gate B`)

- [ ] **Logit numerical parity (`fp32`):** Evaluate against proposed target `max_abs_diff <= 1e-4` (**not yet demonstrated**) across `stage6a_v2` prompts at `T = 1, 16, 128, 512`; record **actual numerical differences** (max/mean abs error) and top-1 argmax match in export validation report.
- [ ] **Autoregressive sequence agreement (`T=0.0, rep=1.0` & `rep=1.12`):** Record exact greedy-token agreement vs Python `generate_tokens` on `math_01`, `sci_05`, `cs_04`, `gk_05` through `eos_token_id=3` or `max_new_tokens=192`.
- [ ] **Repetition penalty parity:** Confirmed `penalty_scope="generated"`, flat unique set, `vals / penalty` vs `vals * penalty` matches `nexus/evaluation/generate.py`.
- [ ] **Candidate sampling profile validated (`T=0.6, top_k=25, rep=1.12`):** Tested on `Exp-1b` in Python + ONNX before locking default UI sampler settings.
- [ ] **If `fp16`/`int8` quantization is separately approved later:** Separate full `stage6a_v2` parity + quality delta measured before replacing `fp32`.

## 5. Browser Inference Tests (`Gate C`)

- [ ] **Web Worker execution:** Inference runs off the main thread; typing, scrolling, and Cancel/Stop remain responsive.
- [ ] **Single-threaded SIMD WASM baseline verified:** Generates real `Exp-1b` output in Chrome/Edge and Firefox desktop with `numThreads=1` until production-origin `COOP`/`COEP`/`CORP`/`CORS`/HF redirect behavior is verified.
- [ ] **Optional WebGPU (separately approved only):** Disabled by default; enabled only after separate approval and browser parity/equivalence testing.
- [ ] **Single-turn prompt isolation & resource disposal:** Repeated runs (`20+` turns in local UI thread) confirm prior turns are NOT injected into model prompts and tensors/inference resources dispose cleanly on **success, error, and cancellation** paths.
- [ ] **Context limit protection tested:** Prompt exceeding `512 - max_new_tokens` triggers clear UI warning instead of silent truncation or `position_embedding` index error.

## 6. Model Loading, Caching & Cancellation (`Gate C`)

- [ ] **No homepage preload:** Network panel shows zero ONNX weight requests on `/` initial page load.
- [ ] **All 7 FSM states verified:** `NOT_LOADED`, `CHECKING_DEVICE`, `DOWNLOADING`, `VERIFYING`, `INITIALIZING`, `READY`, `ERROR`.
- [ ] **SHA-256 tamper test passes (checked before ORT init):** Corrupted/modified cached or downloaded ONNX, **external ONNX weight/data files** (if any), tokenizer, or config fails comparison against trusted app-pinned digest, deletes bad cache entry, and refuses `InferenceSession.create`.
- [ ] **Cache hit verified:** Reloading page and clicking `Load NEXUS` reuses OPFS/Cache API artifact without re-downloading over network, still passing SHA-256 `VERIFYING` before ONNX init.
- [ ] **Cancel & mutex tested:** Clicking Load twice is debounced/ignored; cancelling download aborts `fetch`; clicking `Stop` mid-generation stops cleanly (cancellation checked between steps, may wait for current ONNX op) and disposes tensors/resources.

## 7. Mobile Compatibility (`Gate C/D`)

- [ ] **Responsive layout verified (`375x667`, `390x844`, `768x1024`, `1440x900`):** Zero horizontal overflow; mobile drawer works; composer clears virtual keyboard (`100dvh`).
- [ ] **Capability-aware handling tested:** Simulated/real low-memory or unsupported runtime shows honest compatibility warning instead of crashing silently or calling an external API.
- [ ] **Real mobile device test recorded (or explicit unsupported notice):** Test on real iOS Safari and Android Chrome; if iOS Safari OOMs on `fp32` (`~70 MB`), either ship verified `int8` or explicitly gate mobile inference with an honest disclaimer.

## 8. Performance Measurement (`Gate C/E`)

Publish **only measured values** on `/benchmarks` (`0` estimates presented as measurements):
- [ ] Initial static site transfer & First Contentful Paint measured.
- [ ] Model artifact download size (MB) & duration (s) recorded.
- [ ] ORT initialization latency (ms) recorded.
- [ ] Time to first token (TTFT, ms) recorded.
- [ ] Sustained tokens/sec (`64` / `128` / `192` token runs) recorded.
- [ ] Peak browser memory (where exposed via Chrome `performance.measureUserAgentSpecificMemory` / DevTools) recorded alongside exact CPU/browser/OS string.
- [ ] Stateless latency baseline measured before optimization decisions (per-step latency vs `T`, TTFT, `64`/`128`/`192` tokens) before considering KV caching, logit slicing, WebGPU, or quantization.

## 9. Website Functionality & Evidence Fidelity (`Gate D`)

- [ ] Chat-first `/` experience immediately visible (`Load NEXUS`, suggested prompts, visible experimental & single-turn disclaimers).
- [ ] Dedicated `/playground` route shares singleton local Web Worker inference engine (zero duplicate download) with formatted prompt inspection and token counts.
- [ ] Conversation CRUD verified: New chat, Rename, Delete single, Clear all, Copy response, Regenerate, Length (`64`/`128`/`192`), Dark/Light theme, Local Export (`.json` / `.md`).
- [ ] All routes resolve (`200 OK`) in static export build: `/`, `/playground`, `/research`, `/benchmarks`, `/architecture`, `/docs`, `/about`.
- [ ] Every chart/metric on `/research` and `/benchmarks` matches saved repo JSON/markdown artifacts (`NEXUS_EXPERIMENT_COMPARISON_REPORT.md`, `EXP1B_*`, `EXP0_*`), preserving `sft_val` non-comparability caveats, `gsm8k_test 2/100` accidental-hit disclosure (`0/100` genuine arithmetic), and negative findings (`Exp-1c v2` math vs science trade-off).

## 10. Privacy & Security (`Gate E`)

- [ ] **CSP verified live in browser DevTools (draft not assumed):** Zero CSP violations on WASM initialization (`'wasm-unsafe-eval'`), Web Worker, Next.js hydration, styles/charts, and exact verified HF Hub redirect origins; `'unsafe-eval'` absent.
- [ ] **COOP/COEP/CORP & CORS verified live:** Tested from deployed origin against pinned HF Hub `resolve/<sha>/` redirects (confirming exact `Access-Control-Allow-Origin`, `CORP`, `Content-Length`, and `SharedArrayBuffer` compatibility or single-thread WASM choice).
- [ ] **No NEXUS/third-party prompt transmission verified:** DevTools Network tab shows zero prompt/completion requests to NEXUS servers or third-party inference services when submitting prompts, regenerating, or clearing history; storage eviction, clearing, and shared-device disclaimers shown (no absolute claim that browser data can never leave the device).
- [ ] **Markdown XSS & remote image block tests pass:** `<script>alert(1)</script>`, `<img src=x onerror=alert(1)>`, `[x](javascript:alert(1))`, and `![t](https://example.com/pixel.png)` render inertly with **zero external image requests** and zero clickable JS links.
- [ ] **Secret & dependency audit clean:** `npm audit --omit=dev` clean; regex scan over `web/` and `web/out/` confirms zero `HF_TOKEN`, API keys, `.pt` checkpoints, or unauthorized endpoints.

## 11. Public Deployment Verification (`Gate E`)

- [ ] **Hugging Face Hub repo pinned:** Public model repo contains `model.onnx`, `tokenizer.json`, `model_config.json`, `artifacts_manifest.json`, and `README.md` model card; web config pins immutable 40-char commit SHA.
- [ ] **Cloudflare Pages Free build clean:** `next build` (`out/`) succeeds from clean lockfile (`npm ci`), under `25 MiB` per Cloudflare asset limit.
- [ ] **Cross-origin headers & redirects verified from live domain:** Live Cloudflare Pages URL downloads pinned HF Hub artifact across full redirect chain (`Access-Control-Allow-Origin`, `CORP`, `COOP`/`COEP` compatibility if used, and `Content-Length` verified in real browser).

## 12. Separate Explicit Stage Approval Gates

> Passing technical checks in any section above does **not** automatically authorize the next stage. Each gate requires separate explicit user approval:

- [ ] **Gate 1 — Export validation approval:** Permission to use `Exp-1b` as the provisional candidate for `fp32` ONNX export and Python parity validation only.
- [ ] **Gate 2 — Browser application implementation approval:** Permission to scaffold and build `web/` (plus separate approval if proposing `fp16`/`int8`, KV cache, or WebGPU optimizations).
- [ ] **Gate 3 — Artifact upload / publication approval:** Permission to upload model, external weight/data files (if any), tokenizer, config, and model card to public Hugging Face Hub.
- [ ] **Gate 4 — Website deployment approval:** Permission to deploy `web/out/` to Cloudflare Pages Free and verify live production-origin headers/inference.
- [ ] **Gate 5 — Public release approval:** Permission to publicly release/announce NEXUS Gen-0 v0.1.
