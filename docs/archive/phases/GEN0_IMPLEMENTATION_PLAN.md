# NEXUS Gen-0 v0.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task once explicitly authorized. Steps use checkbox (`- [ ]`) syntax for tracking. **IMPLEMENTATION IS NOT YET AUTHORIZED — DO NOT EXECUTE WITHOUT EXPLICIT APPROVAL.**

**Goal:** Deliver NEXUS Gen-0 v0.1 as a ₹0-cost, static-hosted Next.js ChatGPT-style AI research web application running client-side `NEXUS-20M` inference and local conversation storage via ONNX Runtime Web, backed by transparent verified research and benchmark pages.

**Architecture:** Python exports and verifies the provisional `Exp-1b` PyTorch checkpoint (`nexus-20m`, `17,465,088` params) to `fp32` ONNX first (`nexus/export/`). A static Next.js (`output: 'export'`) frontend hosted on Cloudflare Pages Free exposes `/` (ChatGPT-style chat homepage) and `/playground` (dedicated testing route), sharing a singleton Web Worker hosting a parity-verified `tokenizer.json` ByteLevel BPE tokenizer, single-turn-default `512`-token prompt builder, WebCrypto SHA-256 verification (covering model, external ONNX weight/data files, tokenizer, and config) against expected hashes pinned in trusted app release config, OPFS/Cache API model caching, and single-threaded SIMD WASM baseline ONNX Runtime Web inference against immutable Hugging Face Hub commit-pinned weights, while IndexedDB stores local conversation history for display only.

**Tech Stack:** Python 3.12 (`torch`, `onnx`, `onnxruntime`, `tokenizers==0.22.2`), Next.js (App Router static export), React, TypeScript, Tailwind CSS, shadcn/ui, Lucide Icons, Framer Motion, Recharts, `onnxruntime-web`, `react-markdown`, `Cloudflare Pages Free`, `Hugging Face Hub`.

**Spec:** [NEXUS_GEN0_PRODUCT_SPEC.md](../../PRODUCT_SPEC.md) | [UI_DESIGN_SPEC.md](../../UI_DESIGN_SPEC.md) | [TECHNICAL_ARCHITECTURE.md](../../TECHNICAL_ARCHITECTURE.md) | [SECURITY_PRIVACY.md](../../SECURITY_PRIVACY.md) | [GEN0_RELEASE_CHECKLIST.md](../../GEN0_RELEASE_CHECKLIST.md)

## Global Constraints

- Strict ₹0 budget: static Cloudflare Pages Free site + public Hugging Face Hub artifacts; zero paid APIs, GPUs, servers, or databases.
- Authenticity: 100% responses from real NEXUS checkpoint; zero external LLMs, hidden fallbacks, or simulated outputs.
- No training, retraining, `Exp-2a`, new model experiments, dataset edits, or checkpoint overwrites are part of Gen-0 v0.1 web deployment.
- Baseline candidate: provisional `Exp-1b` (`a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872`) + `tokenizer.json` (`ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`).
- Single-turn inference default: IndexedDB stores/displays local threads, but previous turns MUST NOT be included in model prompts until multi-turn behavior is independently tested and approved.
- Hard context ceiling: `512` tokens including formatting and output reservation; never silently truncate current prompt.
- Cloudflare Pages `25 MiB` per-file static asset limit (verify live provider limits in Phase 0; `model.onnx` hosted on HF Hub, never in Cloudflare `out/`).
- No preloading model on homepage; explicit user load + mandatory WebCrypto SHA-256 verification against digests pinned in trusted app release config before `InferenceSession.create(...)`.
- **Separate Approval Gates:** Approving `Exp-1b` means permission to use it as a **provisional candidate for export validation only** — NOT permission to ship, publish, or deploy. Passing technical tests never automatically authorizes the next stage. Maintain separate explicit approvals for: (1) export validation, (2) browser application implementation, (3) artifact upload/publication, (4) website deployment, and (5) public release.
- **FP32 First & Optimization Approvals:** `fp32` ONNX export and parity validation must precede any quantization. `fp16`/`int8` experiments, KV caching, WebGPU optimization, and other performance changes require **separate explicit approval** after real desktop and mobile measurements.
- **Stale-Doc Cleanup Separate:** Updating stale existing docs (`README.md`, `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `docs/EXPERIMENT_LOG.md`, `08_WEBSITE_AND_DEPLOYMENT.txt`) remains separately authorized.
- **Initial Runtime Baseline:** Single-threaded SIMD WASM (`numThreads = 1`) is the initial baseline until production-origin `COOP`, `COEP`, `CORP`, `CORS`, and HF CDN redirect compatibility are verified.
- **Storage & Markdown Safety:** Remote Markdown images are explicitly disabled in model-generated output; IndexedDB/OPFS/Cache API are subject to browser support, quotas, clearing, eviction, and shared-device exposure.
- Preserve existing repo experiments, JSON results, and uncommitted audit reports; stop at every explicit gate.

## Review Focus

- **CSP, CORS, HF redirect origins & COOP/COEP (verification required):** Do not assume `COEP: require-corp`, HF Hub `CORP`/`CORS`, redirect origins, or Next.js static export CSP rules work without testing live headers and CDN redirect chains in Phases 0 and 5.
- **ByteLevel BPE regex, streaming UTF-8 & seam parity (`ae748482...`):** Neither a custom TS implementation nor a third-party tokenizer may be accepted until passing 100% golden-vector encode/decode parity against `tokenizers==0.22.2` (including `"Question: <q>\nAnswer:"` without trailing space, contractions, newlines, and partial UTF-8 bytes).
- **Stateless autoregressive latency & memory cost:** Without KV cache, `192` generated tokens run `192` full forward passes (quadratic attention + repeated logit buffer copies). Measure real desktop/mobile browser latency and memory before deciding on KV caching, logit slicing, WebGPU, or quantization.
- **Weight-tying (`lm_head == token_embedding`) & dynamic quantization corruption:** Naive ONNX `int8` dynamic quantization or constant-folding can break tied weights (`3.07M` shared params) or distort greedy decoding — validate `fp32` parity first and require separate approval + `stage6a_v2` parity checks before any quantization.
- **Single-turn conditioning vs local thread display & tensor leaks:** `Exp-1b` has `0` multi-turn training rows (keep single-turn default; never mix prior turns into prompts), and every ORT step must call `tensor.dispose()` to avoid WASM heap growth or mobile tab OOM.

---

## Phase Dependencies Overview

```text
Phase 0 (Pre-Export Decisions & Header/Host Spike)
   |
   v
Phase 1 (Python ONNX Export, Tokenizer Golden Vectors & Parity Validation)
   |
   +--> Phase 2 (Browser Inference Engine Spike: TS Tokenizer + ORT Web Worker)
   |       |
   |       v
   |    Phase 3 (Next.js Chat-First UI + IndexedDB Storage + Loading FSM)
   |       |
   +--> Phase 4 (Verified Research, Benchmarks, Architecture & Docs Pages)
           |
           v
        Phase 5 (Security Hardening, Mobile/Device Benchmarks & Release QA)
           |
           v
        Phase 6 (User-Approved HF Hub Artifact Upload & Cloudflare Pages Deploy)
```

---

### Phase 0: Pre-Export Decisions, Host Verification & Stale Docs Sync

**Dependencies:** Approval of this plan and decisions listed under Unresolved Decisions below.
**Deliverables:**
- Live probe verifying Cloudflare Pages Next.js static export support (`output: 'export'`), HF Hub `resolve/<sha>/` full redirect origins, CORS, `Content-Length`, `Cross-Origin-Resource-Policy`, `COOP`/`COEP` compatibility, draft CSP feasibility, and exact `onnxruntime-web` WASM binary sizes (`< 25 MiB` check).
- Confirmed decisions on: `Exp-1b` provisional candidate confirmation, candidate sampler validation (`T=0.6, top_k=25, rep=1.12`), tokenizer selection criteria, and optional quantization policy.
- Dataset license verification checklist: check exact upstream licenses/snapshots for all datasets referenced in Gen-0 docs (currently **pending verification** — do not assert blanket licenses).
- Recommended updates to stale repo docs (`README.md`, `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `docs/EXPERIMENT_LOG.md` removing false `no_repeat_ngram_size=3` claim).

**Acceptance Criteria:**
- Live HTTP header matrix recorded from HF Hub CDN (`cors`, `corp`, `content-length`, redirect origins, `coop`/`coep` test result).
- `onnxruntime-web` WASM bundle asset sizes measured (`<= 25 MiB` per file).

---

### Phase 1: Python ONNX Export & Numerical Parity (`Gate A` & `Gate B`)

**Files (Planned):**
- Create: `nexus/export/export_onnx.py`
- Create: `nexus/export/validate_export.py`
- Create: `scripts/export_web_artifacts.py`
- Create: `tests/test_export_parity.py`
- Modify: `pyproject.toml` (only if `onnx` / `onnxruntime` dev/export optional dependency group approved)

**Dependencies:** Phase 0; read-only access to `Exp-1b` `best_val.pt` (`a6eb2e76...`) and `tokenizer.json` (`ae748482...`).
**Tasks:**
- [ ] Generate deterministic tokenizer golden vector suite (`100+` diverse strings covering STEM, GSM8K digits, `Question: ...\nAnswer:`, `\n\n`, UTF-8, special tokens) from `tokenizers==0.22.2`.
- [ ] Export `NexusTransformer` (`Exp-1b`, `fp32`, opset `17/18`, dynamic `[1, seq_len]` `input_ids`) to ONNX (noting any external weight/data files) and verify `onnx.checker.check_model`.
- [ ] Validate numerical logit parity (`max_abs_diff <= 1e-4` is a **proposed target, not an already demonstrated result**) across `T=1, 16, 128, 512`, and end-to-end greedy sequence agreement on `stage6a_v2` prompts at `rep=1.0` & `1.12` between PyTorch and `onnxruntime` Python. Record **actual numerical differences** and **greedy-token agreement** in the export validation report.
- [ ] Benchmark candidate sampling profile (`T=0.6, top_k=25, rep=1.12`, `max_new=64/128/192`) in Python vs `T=0.0, rep=1.12` on `Exp-1b`.
- [ ] Emit machine-readable `artifacts_manifest.json` (informational metadata) containing exact file bytes for model and any external data files, `source_checkpoint_sha256`, `tokenizer_sha256`, and `onnx_sha256`.

> **Quantization Deferred:** `fp16` and `int8` quantization experiments are **excluded from Phase 1 baseline** and require **separate explicit approval** after `fp32` export parity and real browser latency/memory measurements.

**Acceptance Criteria:**
- `pytest tests/test_export_parity.py` passes `100%`.
- Exact `fp32` ONNX (+ external data if any) file bytes, actual `max_abs_diff`, mean diff, and greedy-token agreement recorded; zero edits to source `.pt` checkpoint.

**STOP GATE 1 (Export Validation -> Browser App Implementation):** Present exact `fp32` artifact sizes, actual PyTorch/ONNX numerical differences, greedy-token agreement, and sampling results. Passing Phase 1 does **not** automatically authorize Phase 2 — wait for separate explicit approval for browser application implementation (and separate approval if proposing `fp16`/`int8` experiments).

---

### Phase 2: Browser Inference Engine & Tokenizer Parity Spike (`Gate B/C`)

**Files (Planned):**
- Create: `web/` standalone Next.js + TypeScript scaffold (minimal test harness first, minimal UI styling)
- Create: `web/src/config/releaseArtifacts.ts` (trusted app-pinned SHA-256 & revision config)
- Create: `web/src/inference/tokenizer.ts`
- Create: `web/src/inference/prompt.ts` (single-turn default)
- Create: `web/src/inference/sampler.ts`
- Create: `web/src/inference/loader.ts`
- Create: `web/src/inference/worker.ts`
- Create: `web/tests/tokenizer_parity.test.ts` & browser E2E smoke test

**Dependencies:** Phase 1 golden tokenizer JSON vectors + verified `.onnx` + pinned hashes.
**Tasks:**
- [ ] Evaluate custom TS vs third-party JS/WASM tokenizer (bundle size, CSP, maintenance risk) and require `100%` golden-vector encode/decode parity against `tokenizers==0.22.2` before accepting either option.
- [ ] Implement `loader.ts` 7-state FSM (`NOT_LOADED` -> `CHECKING_DEVICE` -> `DOWNLOADING` -> `VERIFYING` -> `INITIALIZING` -> `READY` -> `ERROR`), WebCrypto SHA-256 verification against expected digests pinned in `releaseArtifacts.ts` (before `InferenceSession.create`), OPFS/Cache API storage, abort cancellation, and mutex lock.
- [ ] Implement `worker.ts` running `onnxruntime-web` with **single-threaded SIMD WASM (`numThreads = 1`) as the initial baseline** (keeping WebGPU optimization, multi-threading, KV caching, and other performance changes behind separate explicit approval), `prompt.ts` (strictly single-turn `Question: <q>\nAnswer:` + 512-token budget guard, excluding prior turns), and `sampler.ts` (`penalty_scope="generated"`, `eos=3`).
- [ ] Prove real `Exp-1b` inference end-to-end in a local headless/live Chromium browser before building visual polish (`08_WEBSITE_AND_DEPLOYMENT.txt` "correctness before polish" principle).

**Acceptance Criteria:**
- Chosen tokenizer passes `100%` golden-vector parity (exact IDs, decoding, special tokens, Unicode, and incremental partial UTF-8 sequences).
- Browser generates identical greedy tokens (`T=0.0, rep=1.0 & 1.12`) to Python ONNX Runtime on `stage6a_v2` smoke prompts (`math_01`, `sci_05`, `cs_04`).
- Tampered SHA-256 test (model, external weight/data files if any, tokenizer) fails against trusted app-pinned digests for both downloaded and cached copies before ORT init and deletes corrupted cache entries.
- Cancellation is checked between steps (may wait for current ONNX op), and tensors/resources dispose cleanly on **success, error, and cancellation** paths.
- Real stateless **desktop and mobile** browser TTFT, tokens/sec, per-step latency vs `T`, and peak memory are measured before proposing any optimizations (KV caching, logit slicing, WebGPU, `fp16`/`int8` quantization).

---

### Phase 3: Chat-First Next.js Application & Local Storage (`Gate D`)

**Files (Planned):**
- Create: `web/src/app/page.tsx` (ChatGPT-style chat-first `/` homepage)
- Create: `web/src/app/playground/page.tsx` (dedicated `/playground` route reusing singleton Web Worker)
- Create: `web/src/app/layout.tsx`, theme provider, `AppShell`
- Create: `web/src/components/chat/*` (`ConversationSidebar`, `ChatWelcomeEmptyState`, `MessageList`, `AssistantMessageCard`, `ChatComposer`, `ModelStatusBanner`, `LimitationsPopover`)
- Create: `web/src/components/playground/*` (`PlaygroundPanel`)
- Create: `web/src/storage/chatDb.ts` (IndexedDB + JSON/Markdown local export)

**Dependencies:** Phase 2 verified Web Worker client API.
**Tasks:**
- [ ] Implement responsive desktop (`260px` collapsible sidebar) and mobile (`< 768px` drawer, `100dvh` virtual keyboard-safe composer) layouts per [UI_DESIGN_SPEC.md](../../UI_DESIGN_SPEC.md).
- [ ] Keep `/` clean and ChatGPT-style (`"An independently built language model"`, `Load NEXUS` CTA, zero preload, 4 suggested prompts, single-turn notice); wire `/playground` to the same singleton Web Worker with formatted prompt preview (`Question: <q>\nAnswer:`), token ID/count breakdown, and timing readouts.
- [ ] Implement IndexedDB conversation CRUD (`New`, `Rename`, `Delete`, `Clear All`, local JSON/MD export) with safe Markdown rendering (`react-markdown` + `remark-gfm`, no `rehype-raw`, URL protocol allowlist, **remote Markdown images explicitly disabled**). Verify prior turns are NEVER sent in Gen-0 model prompts, and display clear storage eviction / shared-device / experimental disclaimers.

**Acceptance Criteria:**
- UI works end-to-end against real Phase 2 Web Worker (`EXP-1b` answers displayed live).
- `next build` (`output: 'export'`) succeeds cleanly with `0` TypeScript/lint errors.
- XSS payload test suite passes (`<script>`, `<img>`, `javascript:` rendered inert).

---

### Phase 4: Research, Benchmarks, Architecture & Documentation Pages (`Gate D`)

**Files (Planned):**
- Create: `scripts/export_web_artifacts.py` (or static data pipeline writing `web/src/data/verified/*.json` from actual repo reports & logs)
- Create: `web/src/app/research/page.tsx`
- Create: `web/src/app/benchmarks/page.tsx`
- Create: `web/src/app/architecture/page.tsx`
- Create: `web/src/app/docs/page.tsx`
- Create: `web/src/app/about/page.tsx`
- Create: `web/src/components/charts/*` (Recharts training curves, Stage6A v2 Mode A/B comparisons, GSM8K breakdown)

**Dependencies:** Phase 3 app shell; verified repo logs (`experiments/logs/`, `EXP0_*`, `EXP1B_*`, `EXP1C_V2_*`, `NEXUS_EXPERIMENT_COMPARISON_REPORT.md`).
**Tasks:**
- [ ] Build static verified data JSONs directly from saved logs/metrics (training curves `metrics.jsonl` if exported from Drive audit or logged step metrics, Stage6A v2 `rep=1.0`/`1.12` tables, `gsm8k_test[:100]` taxonomy including accidental-hit footnote, Stage-1 retention PPL progression).
- [ ] Build `/research`, `/benchmarks`, `/architecture`, `/docs`, `/about` pages obeying strict comparability rules (`sft_val` non-comparability warnings, explicit negative results, real measured browser inference stats from Phase 2/5, zero fabricated data).

**Acceptance Criteria:**
- Every displayed chart number matches source repo report/JSON files 1:1.
- All routes build statically in `out/` and pass link/navigation verification across desktop & mobile.

---

### Phase 5: Security Hardening, Device Benchmarking & Release QA (`Gate C/E`)

**Files (Planned):**
- Create: `web/public/_headers` (Cloudflare Pages CSP + security headers)
- Create: CI workflow updates (optional `.github/workflows/web.yml` if approved)
- Complete: `docs/GEN0_RELEASE_CHECKLIST.md` with measured evidence

**Dependencies:** Phases 2–4 complete.
**Tasks:**
- [ ] Measure and record real performance metrics (desktop Chrome, desktop Firefox, Android Chrome, iOS Safari if capable) into `/benchmarks` verified JSON (`TTFT`, `tok/s`, download size/time, memory, device string).
- [ ] Verify draft CSP (`'wasm-unsafe-eval'`, banned `'unsafe-eval'`, Next.js hydration, exact verified HF redirect origins), `COOP`/`COEP`/`CORP`/CORS headers, zero prompt network requests, secret scan on `web/out/`, `npm audit --omit=dev`, and Cloudflare Pages `<= 25 MiB` per-file rule.
- [ ] Run full manual & Playwright walk-through of every checklist item in [GEN0_RELEASE_CHECKLIST.md](../../GEN0_RELEASE_CHECKLIST.md).

**Acceptance Criteria:**
- All applicable items in `docs/GEN0_RELEASE_CHECKLIST.md` checked with recorded logs/evidence.
- Decision cleanly verified on mobile inference capability (supported vs honest capability gate).

**STOP GATE 2 (Browser QA -> Artifact Upload / Publication):** Present completed Release Checklist, measured desktop and mobile browser TTFT/tokens/sec/memory numbers, security audit output, and exact artifact list. Passing Phase 5 does **not** authorize upload, deployment, or release — obtain separate explicit approvals for each step in Phase 6.

---

### Phase 6: Separately Approved Upload, Deployment & Public Release (`Gate E`)

**Dependencies:** Separate explicit user approvals after Stop Gate 2 (each step below is its own gate):
1. **Approval Gate — Artifact Upload / Publication:**
   - [ ] Upload `model.onnx` (+ any external ONNX weight/data files), `tokenizer.json`, `model_config.json`, `artifacts_manifest.json`, and model card README to public Hugging Face Hub repository; record immutable 40-char commit SHA.
2. **Approval Gate — Website Deployment:**
   - [ ] Compile exact immutable HF commit SHA and trusted expected SHA-256 digests (all files incl. external ONNX data) into `web/src/config/releaseArtifacts.ts`, re-run static build `out/`.
   - [ ] Deploy `web/out/` to Cloudflare Pages Free and run production-origin verification of HTTPS, draft CSP, `COOP`, `COEP`, `CORP`, `CORS`, HF CDN redirects, and live browser inference.
3. **Approval Gate — Public Release:**
   - [ ] Obtain final explicit user approval before publicly releasing/announcing Gen-0 v0.1.

**Acceptance Criteria:**
- Public Cloudflare Pages site runs live browser inference from pinned HF Hub commit SHA within ₹0 limits and passes live `Gate E` smoke check.

---

## Unresolved Decisions Requiring User Approval

Before Phase 0/1 code work starts, the user must decide:
1. **Provisional export-validation approval:** Confirm permission to use `Exp-1b` (`a6eb2e76...`) as the **provisional candidate for export validation only**. *(Not approval to ship, publish, or deploy; no training, `Exp-2a`, or new model experiments are part of Gen-0 v0.1.)*
2. **Optimization & quantization policy:** Start with `fp32` ONNX + single-threaded SIMD WASM baseline only. Confirm `fp16`/`int8` quantization, KV caching, WebGPU optimization, and other performance changes remain behind **separate explicit approval** after real desktop and mobile measurements.
3. **Default decoding settings:** Ship evaluated deterministic `T=0.0, rep=1.12`, or evaluate and adopt candidate `T=0.6, top_k=25, rep=1.12` after Phase 1 Python/ONNX checks?
4. **Tokenizer implementation choice:** Evaluate custom TS vs third-party JS/WASM tokenizer in Phase 2 against bundle size, CSP compatibility, and maintenance risk — accepting whichever passes 100% golden-vector parity against `tokenizers==0.22.2`.
5. **Dataset licensing & stale-doc cleanup (separately authorized):** Verify exact dataset versions/original upstream licenses (currently pending), and separately authorize any cleanup commit updating stale existing docs (`README.md`, `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `docs/EXPERIMENT_LOG.md`, `08_WEBSITE_AND_DEPLOYMENT.txt`) or committing pending reports.
