# NEXUS Gen-0 — Phase 3: Next.js Web Application Report

**Date:** 2026-12-24  
**Status:** Complete locally — **STOP GATE ACTIVE** (no publishing, Hugging Face upload, Cloudflare deployment, or Git commit/push performed)  
**Git HEAD:** `38bbc9e0496a6af5cf2d9372967dcd037beff45c` (`main`, uncommitted workspace changes preserved)

---

## 1. Architecture Summary

- **Framework:** Next.js `15.5.14` (App Router, `output: "export"`, `trailingSlash: true`, `images: { unoptimized: true }`), React `19.1.1`, TypeScript `5.9.3`, Tailwind CSS `4.1.13`.
- **Charts & Markdown:** Recharts `3.2.1` (client-rendered verified metrics), `react-markdown@10.1.0` + `remark-gfm@4.0.1` (no `rehype-raw`, no `dangerouslySetInnerHTML`).
- **Fonts & External Assets:** Local system font stacks only (zero Google Fonts CDN or external runtime requests).
- **Inference Engine:** Canonical Phase 2C Web Worker (`web/src/inference/worker.ts`) bundled via `esbuild` directly into `web/public/worker.js` (`132.7 kB` / `135,854` B) alongside single-threaded SIMD WASM assets (`ort-wasm-simd-threaded.wasm` `14.161 MiB`, `.mjs` `24,738` B) without duplicating or altering inference logic.
- **State & Storage:** Singleton lazy `NexusProvider` React context shared across `/` and `/playground/` (zero preload on mount). Local conversation history persists in IndexedDB (`nexus_gen0_chats_v1`) strictly for display.
- **Artifact Source Gate:** Production static build has no hardcoded Hugging Face URL or local test path. `NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE` is read strictly at compile time for local QA builds only (never from user input).

## 2. Files Added / Updated (Phase 3)

- Configuration & Build: `web/package.json`, `web/tsconfig.json`, `web/next.config.ts`, `web/postcss.config.mjs`, `web/scripts/build-worker.mjs`, `web/public/_headers`, `web/src/app/icon.svg`
- Verified Data: `web/src/data/verified/nexus_data.json` (`44,691` B, extracted from real run logs, `stage6a_v2`, `gsm8k_test[:100]`, and Chrome `159` WASM benchmarks)
- Storage & Providers: `web/src/storage/chatDb.ts`, `web/src/components/providers/NexusProvider.tsx`
- Shared UI & Layout: `web/src/app/globals.css`, `web/src/app/layout.tsx`, `web/src/components/layout/AppShell.tsx`, `web/src/components/shared/ModelStatusBanner.tsx`, `web/src/components/shared/SafeMarkdown.tsx`, `web/src/components/charts/BenchmarkCharts.tsx`, `web/src/components/chat/ChatWorkspace.tsx`
- Routes: `web/src/app/page.tsx`, `web/src/app/playground/page.tsx`, `web/src/app/research/page.tsx`, `web/src/app/benchmarks/page.tsx`, `web/src/app/architecture/page.tsx`, `web/src/app/docs/page.tsx`, `web/src/app/about/page.tsx`
- QA Script: `web/scripts/run-phase3-qa.mjs`

*Untouched canonical files:* `web/src/config/releaseArtifacts.ts`, `web/src/inference/{loader,prompt,sampler,tokenizer,worker,worker_kv_exp}.ts`, `web/tests/tokenizer_parity.test.ts`, both scratch `.onnx` artifacts, and all checkpoints/datasets.

## 3. Application Routes (Static Export)

| Route | Size | First Load JS | Verified Status | Overflow (1440px / 390px) |
| --- | ---: | ---: | --- | --- |
| `/` | 6.94 kB | 165 kB | 200 | 0px / 0px |
| `/playground/` | 2.94 kB | 157 kB | 200 | 0px / 0px |
| `/research/` | 164 B | 106 kB | 200 | 0px / 0px |
| `/benchmarks/` | 113 kB | 215 kB | 200 | 0px / 0px |
| `/architecture/` | 126 B | 102 kB | 200 | 0px / 0px |
| `/docs/` | 126 B | 102 kB | 200 | 0px / 0px |
| `/about/` | 164 B | 106 kB | 200 | 0px / 0px |
| `/_not-found` | 995 B | 103 kB | prerendered | — |
| `/icon.svg` | 0 B | 0 B | prerendered | — |

## 4. UI Features Completed vs Deferred

- **Completed (`/` Chat):** Explicit `Load NEXUS` button (zero preload), 7-state progress/error/retry/cancel/clear-cache banner, collapsible desktop sidebar (`260px`), local IndexedDB CRUD (create, rename, delete, clear all, `.md`/`.json` local export), suggested prompts, `Short (64)`/`Medium (128)`/`Long (192)` presets, streaming `SafeMarkdown`, Copy, Regenerate, Stop generation, unready-draft interception, dark/light theme toggle, mobile slide-over drawer.
- **Completed (`/playground/`):** KV-cache (default) and stateless (fallback) engine selector, live `Question: ...\nAnswer:` formatted prompt preview, configurable experimental sampling controls (`temperature`, `topK`, `repetitionPenalty`, `penaltyScope`), explicit unvalidated-sampling warning, streaming output, Stop, Copy, timing/token telemetry panel.
- **Completed (Research/Transparency pages):**
  - `/research/`: Stage-1 through Exp-1c v2 timeline, negative results, pending-verification dataset licensing table.
  - `/benchmarks/`: Interactive Recharts graphs (`Train EMA-50` vs non-comparable `Run Val Loss`, apples-to-apples Stage-1 retention PPL, `stage6a_v2` Mode A/B comparisons, `Exp-1b` sampling trade-off, Chrome `159` stateless vs KV speedup), `gsm8k_test[:100]` table (`0/100` genuine arithmetic), KV prompt-length sweep.
  - `/architecture/`: Exact `nexus-20m` spec (`17,465,088` params), 5-stage inference pipeline, exact 7-state `loader.ts` FSM (`NOT_LOADED`, `CHECKING_DEVICE`, `DOWNLOADING`, `VERIFYING`, `INITIALIZING`, `READY`, `ERROR`), app-pinned SHA-256 table.
  - `/docs/`: Model Card, Usage Guide, Datasets & Licensing (pending verification), Evaluation Methodology, `#privacy` Security & Privacy, Release Notes & Roadmap.
  - `/about/`: Independent zero-budget framing, principles, GitHub link.
- **Deferred (Out of Scope for Phase 3):** Remote artifact upload & pinned production HF URL (Gate 3), live Cloudflare Pages header/CSP/COOP/COEP/CORS testing, multi-browser/mobile device inference testing, `.gitignore` edits for `web/.next/`, `web/out/`, `web/public/ort/`, `web/public/worker.js`.

## 5. Build & Verification Results

- **Worker bundle (`npm run build:worker`):** PASS (`public/worker.js` `132.7 kB` / `135,854` B).
- **TypeScript (`npm run typecheck`):** PASS (fixed 1 closure-narrowing TS2322 error in `NexusProvider.tsx`).
- **Tokenizer parity (`npm run test:tokenizer`):** `2/2 PASS` (`100%` match across golden vectors, `512`-token budget enforced without truncation).
- **Chrome E2E QA (`node scripts/run-phase3-qa.mjs` against local-artifact static export):** **`status: "PASS"`**
  - All 7 routes HTTP `200`, `0px` desktop (`1440×900`) and mobile (`390×844`) horizontal overflow.
  - `notFoundUrls: []`, `consoleErrors: []`, `pageErrors: []`, `externalRequests: []`.
  - Zero preload: `/` `0`, `/playground/` `0`, `/benchmarks/` `0` artifact requests on initial load.
  - Mobile drawer open/close: `PASS`. Theme toggle: `dark -> light`.
  - Explicit `Load NEXUS` fetched `/artifacts/tokenizer.json` and `/artifacts/model_kv_fp32_exp.onnx`, verified SHA-256 digests, transitioned to `Ready · KV`.
  - Single-turn isolation: identical Turn 1 & Turn 2 prompt in same conversation produced exact match (`328` chars each).
  - Cancel mid-generation: `sawCancelled: true`.
  - IndexedDB reload persistence: `3` assistant messages restored after `page.reload()`.
  - Singleton worker reuse on client-side navigation to `/playground/`: `sharedSingletonReady: true`, `extraArtifactRequests: 0`, Playground generation completed cleanly.
  - Security smoke test (Markdown XSS + remote image + `javascript:` link): `xssExecuted: false`, `renderedImgs: 0`, `badLinks: 0`, `hasDisabledPlaceholder: true`, `externalRequestsDuringSecTest: 0`.
- **Clean production static export (`npm run build` without `NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE`):** PASS (`11/11` static pages).
  - Zero `"/artifacts"` hits in `web/out/_next/`.
  - Largest file in `web/out/`: `ort-wasm-simd-threaded.wasm` = `14.161 MiB` (`14,848,852` B, well below Cloudflare Pages' `25 MiB` per-file cap).
- **Unmodified ONNX Artifact Integrity:**
  - `model_kv_fp32_exp.onnx`: `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90` (exact match)
  - `model_fp32.onnx`: `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6` (exact match)

## 6. Inference Integration Details

- Primary engine: `wasm-simd-1thread-kv` (FP32 KV-cache graph, `82,209,937` B).
- Fallback engine: `wasm-simd-1thread-stateless` (`82,515,843` B), selectable in `/playground/`.
- Pre-init verification: WebCrypto SHA-256 checked against pinned constants in `web/src/config/releaseArtifacts.ts` before ONNX Runtime session creation.
- Single-turn prompt invariant: Only `Question: {question.trim()}\nAnswer:` is sent to the worker; conversation history is never appended.
- No external LLM fallback: Missing or mismatched artifacts display an actionable error notice instead of calling any remote API.

## 7. Security, Privacy & Dependency Audit

- **Static code scan (`web/src/`):** Zero secrets (`hf_`, `sk-`, `AIza`), zero `eval(`, zero actual `rehype-raw` or `dangerouslySetInnerHTML` usages (only 2 prose mentions in `docs/page.tsx` lines 146–147 stating they are excluded).
- **Privacy disclosures:** `/docs/#privacy` states client-side inference and local IndexedDB storage without claiming browser data can never leave the device; discloses storage eviction, clearing, and shared-device risks; clarifies cancellation checks occur between decode steps and tensors are disposed on success/error/cancel.
- **Draft CSP:** `web/public/_headers` retains CSP as draft pending live production origin verification (Hugging Face CDN redirect origins, COOP/COEP/CORP/CORS).
- **Dependency audit (`npm audit --omit=dev`):** **4 advisories (3 high, 1 critical)** affecting `next@15.5.14` (and transitive `postcss`, `sharp`, `tar`). Advisories predominantly target SSR/RSC/Image Optimization/server runtime paths unused by static export (`output: "export"`, `images: { unoptimized: true }`), though upgrading `next`/`postcss` should be evaluated prior to public production release. No blind `npm audit fix` was executed during this phase.

## 8. Known Limitations

1. **Unpinned public artifact URL:** Clean `web/out/` cannot load weights until Gate 3 Hugging Face upload approval pins a public revision URL.
2. **Model capability:** `Exp-1b` (`17.46M`) is strictly an experimental research candidate (`0/100` genuine GSM8K arithmetic, Stage-1 retention PPL `31.99`, high greedy repetition).
3. **Browser coverage:** Tested only on desktop headless Chrome `159`; Firefox, Safari, iOS, and Android remain untested.
4. **Memory telemetry:** Worker WASM peak RSS is not directly measurable via standard browser JS heap APIs.
5. **Licensing:** Upstream dataset license compliance remains marked **pending verification**.
6. **Untracked build artifacts:** `web/.next/`, `web/out/`, `web/public/worker.js`, `web/public/ort/`, and `web/tsconfig.tsbuildinfo` are not yet in `.gitignore` (left unmodified).
7. **Playwright QA bug caught & fixed during Phase 3:** Initial `run-phase3-qa.mjs` asserted Turn 2 equality mid-stream before `Generating client-side` cleared, and missed `/icon.svg` (404 favicon). Both fixed; final run passed cleanly with zero errors.

## 9. Exact Git State

- Branch `main`, HEAD `38bbc9e0496a6af5cf2d9372967dcd037beff45c`.
- Zero commits, pushes, tags, uploads, or deployments performed.
- Existing modified tracked file preserved: `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py`.
- All Phase 0/1/2/2B/2C/3 additions remain untracked in working tree.

## 10. Next Step / Stop Gate

Phase 3 local implementation and verification are complete. **Awaiting explicit user approval** before any of:
1. Reviewing/updating `next` dependency versions for advisory hygiene.
2. Updating `.gitignore` and committing/pushing repository changes.
3. Uploading Exp-1b ONNX artifacts to Hugging Face (Gate 3) and pinning the immutable revision URL.
4. Deploying `web/out/` to Cloudflare Pages and verifying live CSP/CORS/HF redirect headers.
