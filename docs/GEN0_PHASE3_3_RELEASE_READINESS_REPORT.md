# NEXUS Gen-0 v0.1 — Phase 3.3 Release Readiness Report

**Date:** 2026-12-24  
**Branch:** `main`  
**Git HEAD:** `38bbc9e0496a6af5cf2d9372967dcd037beff45c` (ahead/behind: tracked `origin/main` at `38bbc9e`; all Phase 0–3.3 changes uncommitted)  
**Approved UI Baseline:** Phase 3.2 neutral monochrome redesign  
**Status:** **Prepared locally — NOT yet released.** Stop gate active (no commits, pushes, tags, Hugging Face uploads, or Cloudflare deployments).

---

## 1. Release-Readiness Matrix

| Check | Status | Evidence / Notes |
| --- | :---: | --- |
| Source code license (`LICENSE`) | **PASS** | `MIT License`, Copyright (c) 2026 NEXUS-LLM Contributors. |
| `README.md` accuracy & setup docs | **PASS** | Updated from stale Milestone 1 / Vite / NEXUS-5M draft to Gen-0 v0.1 reality (`nexus-20m`, `17,465,088` params, Next.js static export, honest `0/100` GSM8K notice, local dev/build commands). |
| Third-party npm notices | **PASS** | `docs/THIRD_PARTY_NOTICES.md` generated from `web/package-lock.json` (`17` direct permissive deps; zero `UNKNOWN`/`GPL`/`AGPL`/`SSPL`/`Proprietary`; optional `LGPL-3.0-or-later` `sharp`/`libvips` not bundled in `web/out/`). |
| Dataset license verification | **FAIL (Blocker)** | Upstream dataset licenses/revisions (`Cosmopedia`, `FineWeb-Edu`, `SmolTalk`, `GSM8K`) remain **pending verification** before public model-weight redistribution. |
| `.gitignore` coverage | **PASS** | Updated to exclude `web/.next/`, `web/out/`, `web/public/worker.js`, `web/public/ort/`, `web/tsconfig.tsbuildinfo`, `*.jsonl`, `*.onnx_data`, `*.pem`, `*.key`. Verified via `git status -uall --short`. |
| Secret / credential scan | **PASS** | `0` hits across `186` repository text files (`hf_`, `ghp_`, `github_pat_`, `sk-`, `AKIA`, `AIza`, private keys, hardcoded tokens). |
| Forbidden binary / checkpoint scan | **PASS** | `0` `.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.bin`, `.npy`, `.npz`, `.env`, `.pem`, `.key`, `.jsonl` files in repository working tree. |
| Large file check (`> 500 KB`) | **PASS** | Only `web/public/ort/ort-wasm-simd-threaded.wasm` (`14.161 MiB`, now gitignored) and committed `EXP1C_V2_FINAL_REGEX_AUDIT.md` (`0.57 MiB`). |
| App-pinned artifact SHA-256 integrity | **PASS** | Verified exact match on scratch files vs `web/src/config/releaseArtifacts.ts`: KV ONNX `fe74d3ca…`, stateless ONNX `248ec106…`, tokenizer `ae748482…`. |
| Public Hugging Face revision URL | **FAIL (Blocker)** | Not yet uploaded or pinned to a 40-char HF commit SHA (awaiting Gate 3 approval). Clean `web/out/` intentionally shows unavailability notice rather than calling external APIs. |
| Production dependency audit (`--omit=dev`) | **PASS** | `found 0 vulnerabilities` (`next@15.5.31`, `postcss@8.5.35`, `sharp@0.35.6`, `tailwindcss@4.1.18`, `tar` removed). |
| Full dependency audit (incl. `devDependencies`) | **PASS (Accepted)** | `1 low` dev-only advisory (`esbuild@0.27.3`, `GHSA-g7r4-m6w7-qqqr`); `esbuild.serve()` is never invoked. |
| Web TypeScript check (`npm run typecheck`) | **PASS** | `0` errors. |
| Web Worker bundle (`npm run build:worker`) | **PASS** | `web/public/worker.js` `132.7 kB` (`135,854` B). |
| Tokenizer parity (`npm run test:tokenizer`) | **PASS** | `2/2 PASS` (`100%` golden vector match, `512`-token budget enforced). |
| Python regression suite (`pytest -q`) | **PASS** | `56 passed, 1 skipped` in `121.57s` (`tests/test_export_parity.py` skipped — `onnx`/`onnxruntime` not installed in CPU `.venv`). |
| Static export (`web/out/`) completeness | **PASS** | All `13` expected artifacts present (`index.html`, `playground`, `research`, `benchmarks`, `architecture`, `docs`, `about`, `404.html`, `icon.svg`, `worker.js`, `ort/*.wasm`, `ort/*.mjs`, `_headers`). Max file `14.161 MiB` (`< 25 MiB` Cloudflare Pages limit). |
| Clean unpinned production URL check | **PASS** | `0` `"/artifacts"` hits in `web/out/_next/`. |
| Chrome E2E QA (Phase 3.2 verified build) | **PASS** | `status: "PASS"` — all 7 routes `200`, `0px` overflow (`1440×900` & `390×844`), zero preload, SHA-256 check, single-turn exact match, cancel, IndexedDB reload, shared worker on `/playground/`, XSS/remote-image block, `0` console/page/404/external errors. |
| Firefox & Safari desktop testing | **NOT TESTED** | Only desktop headless Chrome `159` verified. |
| Mobile physical devices (iOS Safari / Android) | **NOT TESTED** | Responsive `390×844` viewport tested in Chrome only; real mobile WASM memory/OOM behavior unverified. |
| Worker WASM peak RSS measurement | **NOT TESTED** | Not directly exposed via standard browser JS heap APIs. |
| Live Cloudflare Pages deployment & headers | **NOT TESTED** | Not deployed yet; `web/public/_headers` CSP directive remains commented draft. |
| Live Hugging Face CDN redirect / CORS / CORP | **NOT TESTED** | Must be verified against actual uploaded repo revision (`connect-src` origins, `ACAO`, `Content-Length`, `'wasm-unsafe-eval'`). |
| Multi-turn / system-prompt support | **N/A (Out of scope)** | Single-turn `Question: {q}\nAnswer:` only; 70-token system-prompt candidate empirically rejected in `docs/GEN0_SYSTEM_PROMPT_EVALUATION.md`. |

---

## 2. Exact Files Changed in Phase 3.3

- Modified: `.gitignore` (added Next.js & generated worker/WASM/local-data exclusions; preserved all existing rules)
- Modified: `README.md` (replaced stale Milestone 1 / Vite / NEXUS-5M docs with Gen-0 v0.1 documentation)
- Added: `docs/THIRD_PARTY_NOTICES.md` (verified npm license inventory + pending dataset notice)
- Added: `docs/GEN0_PHASE3_3_RELEASE_READINESS_REPORT.md` (this report)

**Preserved untouched:** `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py` (pre-existing user edit), approved Phase 3.2 UI (`web/src/`), `web/package.json` / `web/package-lock.json`, canonical worker, tokenizer, ONNX artifacts, checkpoints, and all prior reports.

## 3. Unresolved Production Risks & Release Blockers

1. **Dataset licensing blocker (must resolve before publishing weights):** Verify exact licenses, revisions, and attribution terms for `Cosmopedia`, `FineWeb-Edu`, `SmolTalk`, and `GSM8K`.
2. **Unpinned Hugging Face revision (Gate 3 blocker):** Model artifacts are not yet uploaded; `web/src/components/providers/NexusProvider.tsx` intentionally refuses arbitrary user URLs and awaits an immutable 40-char HF commit SHA pinned in app config.
3. **Live CSP / CORS / CDN redirect risk:** `web/public/_headers` keeps CSP commented pending live verification of exact HF CDN redirect origins, `'wasm-unsafe-eval'` compatibility, and Next.js static inline bootstrap scripts.
4. **Mobile & cross-browser risk:** Real iOS Safari (especially `78.4 MiB` FP32 WASM allocation limits), Android Chrome, and desktop Firefox/Safari remain untested. Consider disclosing desktop Chrome as the verified target until real mobile testing completes.
5. **Model capability risk:** `Exp-1b` (`17.46M`) produces `0/100` genuine GSM8K solutions, exhibits repetition, and lacks safety filtering/RLHF. UI disclaimers remain visible and honest.

## 4. Exact Artifact Verification (Unmodified)

- `model_kv_fp32_exp.onnx`: `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90` (`82,209,937` B / `78.40 MiB`)
- `model_fp32.onnx`: `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6` (`82,515,843` B / `78.69 MiB`)
- `tokenizer.json`: `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` (`539,594` B)

## 5. Git Status Snapshot

- Branch `main`, HEAD `38bbc9e0496a6af5cf2d9372967dcd037beff45c`.
- Modified tracked: `.gitignore`, `README.md`, `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py` (pre-existing).
- Untracked: Phase 0–3.3 reports, `nexus/export/*`, `tests/test_diagnostic_benchmark_reporting.py`, `tests/test_export_parity.py`, and source files under `web/` (generated build artifacts `.next/`, `out/`, `public/worker.js`, `public/ort/`, `tsconfig.tsbuildinfo` now cleanly ignored).
- Zero commits, pushes, tags, uploads, or deployments performed.

## 6. Recommended Next Sequence (Requires Explicit Approval)

1. Review `.gitignore`, `README.md`, `docs/THIRD_PARTY_NOTICES.md`, and complete upstream dataset license verification.
2. Approve selective Git commit/push of verified source & docs (keeping `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py` handled intentionally).
3. Approve **Gate 3**: Upload `model_kv_fp32_exp.onnx`, `model_fp32.onnx` (optional fallback), `tokenizer.json`, config, and model card to Hugging Face; pin immutable 40-char commit SHA in app config.
4. Approve **Gate 4**: Deploy `web/out/` to Cloudflare Pages, verify live HF redirects / CORS / CSP / `'wasm-unsafe-eval'`, and test desktop Firefox/Safari + mobile devices.
