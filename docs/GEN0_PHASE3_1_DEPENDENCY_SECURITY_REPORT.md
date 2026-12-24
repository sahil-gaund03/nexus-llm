# NEXUS Gen-0 — Phase 3.1: Dependency Security Audit & Safe Remediation Report

**Date:** 2026-12-24  
**Branch:** `main`  
**Git HEAD:** `38bbc9e0496a6af5cf2d9372967dcd037beff45c` (uncommitted workspace changes preserved)  
**Status:** Complete locally — **STOP GATE ACTIVE** (no commits, pushes, uploads, or deployments performed)

---

## 1. Executive Summary

- Production dependency audit (`npm audit --omit=dev`) reduced from **4 vulnerable packages (3 high, 1 critical — 60 underlying advisories)** to **0 vulnerabilities**.
- Full dependency audit (`npm audit`, including `devDependencies`) reduced from **5 vulnerable packages (1 low, 3 high, 1 critical — 61 underlying advisories)** to **1 low dev-only advisory** (`esbuild@0.27.3`, `GHSA-g7r4-m6w7-qqqr`), intentionally left unchanged because `esbuild.serve()` is never invoked and upgrading requires a breaking `0.27 -> 0.28` toolchain bump.
- **No major-version upgrades** were performed (`next` stayed on `15.5.x` LTS, `tailwindcss`/`@tailwindcss/postcss` stayed on `4.1.x`, `postcss` stayed on `8.5.x`, React stayed on `19.1.1`).
- **Total audited packages shrunk** from `212` to `205` (`tar` completely eliminated by updating `@tailwindcss/postcss` / `tailwindcss` from `4.1.13` to `4.1.18`).
- Full regression verification (`typecheck`, `build:worker`, `test:tokenizer`, Chrome E2E QA across all 7 routes, clean unpinned production static build, and ONNX SHA-256 integrity checks) **passed 100%**.

## 2. Original Vulnerability Baseline

Captured via `npm ls --depth=0`, `npm ls postcss sharp tar`, `npm audit --json`, and `npm audit --omit=dev --json` before any edits:

| Scope | Total Packages | Info | Low | Moderate | High | Critical | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `npm audit --omit=dev` | — | 0 | 0 | 0 | 3 | 1 | **4** |
| `npm audit` (all deps) | 212 | 0 | 1 | 0 | 3 | 1 | **5** |

Exact vulnerable dependency paths in baseline:
- `next@15.5.14` (direct, `dependencies`) — **31 advisories**
- `postcss@8.5.6` (direct, `dependencies`) and `next@15.5.14 -> postcss@8.4.31` (nested transitive) — **4 advisories**
- `next@15.5.14 -> sharp@0.34.5` (transitive optional dependency) — **3 advisories**
- `@tailwindcss/postcss@4.1.13 -> @tailwindcss/oxide@4.1.13 -> tar@7.5.24` (transitive, `dependencies`) — **22 advisories**
- `esbuild@0.27.3` (direct, `devDependencies`) — **1 advisory**

## 3. Advisory-by-Advisory Analysis

### A. `next@15.5.14` (31 advisories — Fixed via `next@15.5.31`)
- **Critical (3):**
  - `GHSA-p293-qw3h-jr36` (`CVE-2026-75604`, `<15.5.24`): Windows-hosted server path traversal / RCE via Pages/App Router without Cache Components. *Server runtime only — not in static `out/`, but still patched.*
  - `GHSA-2xp9-vwfh-vxw4` (`<15.5.24`): Image Optimization API RCE on AVIF (`libheif` via `sharp`). *`images: { unoptimized: true }`, zero `next/image` usage.*
  - `GHSA-2464-fhr4-w9xw` (`<=15.5.27`): Image Optimization API RCE on SVG (`CVE-2026-96889` / `librsvg` via `sharp`). *Not used in static export.*
- **High (10):** `GHSA-q4gf-8mx6-v5v3` (`<15.5.15`), `GHSA-8h8q-6873-q5fj` (`<15.5.16`), `GHSA-mg66-mrh9-m8jx` (`<15.5.16`), `GHSA-c4j6-fc7j-m34r` (`<15.5.16`), `GHSA-492v-c6pp-mqqv` (`<15.5.16`), `GHSA-267c-6grr-h53f` (`<15.5.16`), `GHSA-36qx-fr4f-26g5` (`<15.5.16`), `GHSA-m99w-x7hq-7vfj` (`<15.5.21`), `GHSA-89xv-2m56-2m9x` (`<15.5.21`), `GHSA-p9j2-gv94-2wf4` (`<15.5.21`), `GHSA-p3m5-59mp-jv5r` (`<=15.5.27`), `GHSA-26hh-7cqf-hhc6` (`<15.5.18`). *(12 high total; all target SSR/RSC, Middleware/Proxy, Server Actions, WebSocket upgrades, or rewrites — none used by NEXUS static export, confirmed via grep for `use server`, `next/headers`, `next/server`, `next/image`, `beforeInteractive` returning 0 hits).*
- **Moderate / Low (16):** `GHSA-3g8h-86w9-wvmq`, `GHSA-ffhc-5mcf-pf4q`, `GHSA-vfv6-92ff-j949`, `GHSA-gx5p-jg67-6x7h`, `GHSA-h64f-5h5j-jqjh`, `GHSA-wfc6-r584-vfw7`, `GHSA-68g3-v927-f742`, `GHSA-4633-3j49-mh5q`, `GHSA-4c39-4ccg-62r3`, `GHSA-q8wf-6r8g-63ch`, `GHSA-955p-x3mx-jcvp`, `GHSA-4jqv-mc3x-m676`, `GHSA-mcj8-r9mp-w47p`, `GHSA-7qx7-33qx-rqx2`, `GHSA-f3mh-rxg3-f5g2`, `GHSA-pc58-hwjq-p385`. All patched in `<=15.5.28`; cumulatively resolved by `next@15.5.31`.
- **Static Export Reachability:** Build-time tooling only; no Next.js Node/Edge runtime runs on Cloudflare Pages. Still upgraded to `15.5.31` to eliminate dev/build-machine exposure and known advisories.

### B. `postcss@8.5.6` & nested `postcss@8.4.31` (4 advisories — Fixed via `postcss@8.5.35` + override)
- `GHSA-qx2v-qp2m-jg93` (moderate, `<8.5.10`): XSS via unescaped `</style>` in CSS stringify output.
- `GHSA-6g55-p6wh-862q` (high, `<=8.5.11`): Arbitrary file read via attacker-controlled `sourceMappingURL`.
- `GHSA-r28c-9q8g-f849` (high, `<=8.5.17`): Path traversal in previous source-map auto-loading (`sourceMappingURL`).
- `GHSA-fxqj-rqcc-2cmp` (moderate, `<=8.5.22`): Incomplete fix of `GHSA-6g55-p6wh-862q` when `from` is unset.
- **Root Cause / Reachability:** Runs only at build time on trusted local CSS (`src/app/globals.css`). Not shipped into browser runtime bundle. Note: `next@15.5.31` still declares nested `postcss: "8.4.31"`, so `overrides.next.postcss = "$postcss"` forces a single deduped `postcss@8.5.35`.

### C. `sharp@0.34.5` (3 advisories — Fixed via `sharp@0.35.6` override)
- `GHSA-f88m-g3jw-g9cj` (high, `<0.35.0`): `libvips` vulnerabilities (`CVE-2026-33327/33328/35590/35591`).
- `GHSA-rgj7-g3m4-5g8c` (high, `<0.35.4`): `libheif` vulnerabilities (`GHSA-g89c-p67h-r497`, `GHSA-2jg2-4ch7-h545`).
- `GHSA-wq5f-xc86-pv6w` (high, `<0.35.5`): `librsvg` vulnerability (`CVE-2026-96889`).
- **Root Cause / Reachability:** Transitive optional dependency of `next`; NEXUS uses `images: { unoptimized: true }` and has zero `next/image` imports. `next@15.5.31` accepts `^0.34.3 || ^0.35.5`; pinning `overrides.next.sharp = "^0.35.5"` resolves to `0.35.6` (Node `>=20.9.0`; local Node is `v26.13.1`).

### D. `tar@7.5.24` (22 advisories — Eliminated via `@tailwindcss/postcss@4.1.18`)
- High (21) + Moderate (1): `GHSA-25mm-r35j-6hgm`, `GHSA-mhqm-9wj8-w7r4`, `GHSA-jmj2-9c5q-vw73`, `GHSA-hqgx-p3r3-2cfg`, `GHSA-gvrf-jx37-rjv5`, `GHSA-6wwr-g865-f46r`, `GHSA-4pf9-5fpx-xmr6`, `GHSA-3wwj-8j6r-q339`, `GHSA-98v3-7xjr-fg83`, `GHSA-wpwg-r92p-fjjh`, `GHSA-rgjp-p5j7-w36x`, `GHSA-qv2w-fc3h-pm27`, `GHSA-p96f-8xj2-g85p`, `GHSA-mpg7-vg3p-wc3m`, `GHSA-ffhw-4r4q-5cwv`, `GHSA-7c32-79xj-j3jp`, `GHSA-72fp-85cc-g945`, `GHSA-xm6h-2993-3ch9`, `GHSA-9hmx-4f52-v64x`, `GHSA-5qxq-cgm8-6j7r`, `GHSA-343g-5v7x-x325`, `GHSA-9239-v992-p74f`.
- **Root Cause / Reachability:** Pulled exclusively by `@tailwindcss/oxide@4.1.13` (`tar: "^7.4.3"`). `@tailwindcss/oxide@4.1.15+` completely removed `tar`. Upgrading `@tailwindcss/postcss` and `tailwindcss` to minimal `4.1.18` removed `tar` from the entire dependency graph without requiring a breaking `tar@8` upgrade.

### E. `esbuild@0.27.3` (1 advisory — Intentionally Deferred / Unreachable)
- `GHSA-g7r4-m6w7-qqqr` (low, `>=0.27.3 <0.28.1`): Path traversal / arbitrary file read when running `esbuild.serve()` dev server on Windows (`path.Clean()` mishandling backslashes).
- **Reachability:** Verified across `web/scripts/*.mjs`: `esbuild` is imported solely as `{ build }` in `build-kv-spike.mjs` (L5, L15), `build-spike.mjs` (L5, L16), and `build-worker.mjs` (L5, L16). `esbuild.serve()` is **never called**. Not included in `web/out/`.
- **Why Deferred:** Fix requires `0.27.3 -> 0.28.1+` (flagged `isSemVerMajor: true` by npm; includes Go 1.26 toolchain & binary verification packaging changes).

## 4. Official References

- Next.js advisories: `https://github.com/advisories/GHSA-p293-qw3h-jr36`, `https://github.com/advisories/GHSA-2xp9-vwfh-vxw4`, `https://github.com/advisories/GHSA-2464-fhr4-w9xw` (and Next.js 15.5 Maintenance LTS security releases `15.5.24` / `15.5.28` / `15.5.29` / `15.5.31`).
- PostCSS advisories: `https://github.com/advisories/GHSA-6g55-p6wh-862q`, `https://github.com/advisories/GHSA-fxqj-rqcc-2cmp`, `https://github.com/advisories/GHSA-r28c-9q8g-f849`, `https://github.com/advisories/GHSA-qx2v-qp2m-jg93` (patched `>=8.5.23`).
- Sharp advisories: `https://github.com/advisories/GHSA-f88m-g3jw-g9cj`, `https://github.com/advisories/GHSA-rgj7-g3m4-5g8c`, `https://github.com/advisories/GHSA-wq5f-xc86-pv6w` (patched `>=0.35.5`).
- node-tar advisories: `https://github.com/advisories/GHSA-7c32-79xj-j3jp` (and 21 coordinated `node-tar` advisories fixed in `8.0.2+`, eliminated here by removing `tar`).
- esbuild advisory: `https://github.com/advisories/GHSA-g7r4-m6w7-qqqr` (patched `>=0.28.1`).

## 5. Before / After Dependency Table

| Package | Type | Before | After | Status |
| --- | --- | --- | --- | --- |
| `next` | Direct (runtime/build) | `15.5.14` | `15.5.31` (exact) | **Fixed** (31 advisories resolved) |
| `postcss` (root) | Direct (build) | `8.5.6` | `8.5.35` (`^8.5.23`) | **Fixed** (4 advisories resolved) |
| `postcss` (under `next`) | Transitive | `8.4.31` | `8.5.35` deduped (`overrides.next.postcss = "$postcss"`) | **Fixed** |
| `sharp` (under `next`) | Transitive optional | `0.34.5` | `0.35.6` (`overrides.next.sharp = "^0.35.5"`) | **Fixed** (3 advisories resolved) |
| `@tailwindcss/postcss` | Direct (build) | `4.1.13` | `4.1.18` (exact) | **Fixed** (dropped `tar`) |
| `tailwindcss` | Direct (build) | `4.1.13` | `4.1.18` (exact) | **Fixed** (aligned with `@tailwindcss/postcss`) |
| `tar` | Transitive (via `@tailwindcss/oxide`) | `7.5.24` | *Removed* | **Eliminated** (22 advisories gone) |
| `esbuild` | Direct (`devDependencies`) | `0.27.3` | `0.27.3` (unchanged) | **Deferred** (dev-only, unreachable) |
| `react` / `react-dom` | Direct | `19.1.1` | `19.1.1` | Unchanged |
| `onnxruntime-web` | Direct | `1.31.1` | `1.31.1` | Unchanged |

Total packages audited: `212` → `205` (`-7` net packages; extraneous `@emnapi/runtime` gone).

## 6. Remediation Decisions

- **Fixed (38+22 = 60 advisories across 4 packages):** Patched via minimal non-breaking updates + targeted `overrides` inside `next` so fresh installs cannot regress to `postcss@8.4.31` or `sharp@0.34.5`.
- **Not Applicable to Static Deployment Architecture:** All Next.js SSR/RSC/Middleware/Server Action/ImageOpt advisories and all `postcss`/`sharp`/`tar` build-time advisories do not execute in Cloudflare Pages static runtime; they were still remediated cleanly for build/dev-machine hygiene.
- **Unresolved / Deferred:** `esbuild@0.27.3` (`GHSA-g7r4-m6w7-qqqr`, low, dev-only, `serve()` never called). Avoided `npm audit fix --force` to prevent unrequested `0.28.x` toolchain churn.
- **Requiring Further Investigation:** None in npm dependency tree. Draft CSP headers, HF CDN redirect origins, and dataset licensing remain separate tracked gates.

## 7. Remaining Vulnerabilities & Residual Risk

- `npm audit --omit=dev`: **`found 0 vulnerabilities`**.
- `npm audit`: **`1 low severity vulnerability`** (`esbuild@0.27.3`, `GHSA-g7r4-m6w7-qqqr`). Residual risk: negligible unless someone invokes `esbuild.serve()` on Windows against untrusted requests, which repository scripts never do.
- No claim is made that the entire workspace is vulnerability-free (only `npm audit --omit=dev` reports 0; `npm audit` retains 1 low dev advisory, and `npm warn install-scripts` notes `esbuild@0.27.3` and `protobufjs@7.6.6` postinstall scripts).

## 8. Build & Regression Test Results

- `npm run typecheck`: **PASS** (0 errors).
- `npm run build:worker`: **PASS** (`public/worker.js` `132.7 kB`).
- `npm run test:tokenizer`: **PASS** (`2/2`, `100%` golden vector match, `512`-token budget enforced).
- Local static export (`NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE=/artifacts npm run build`): **PASS** (`Next.js 15.5.31`, `11/11` static pages).
- Chrome E2E QA (`node scripts/run-phase3-qa.mjs`): **`status: "PASS"`**
  - All 7 routes HTTP `200`, `0px` desktop (`1440×900`) & mobile (`390×844`) overflow.
  - Zero preload: `/` `0`, `/playground/` `0`, `/benchmarks/` `0`.
  - Mobile drawer: `PASS`; theme toggle: `dark -> light`.
  - `Load NEXUS` + SHA-256 verification -> `Ready · KV`; Turn 1 & Turn 2 exact single-turn match (`328` chars); cancel mid-generation (`sawCancelled: true`); IndexedDB reload (`3` msgs).
  - Singleton worker reused on `/playground/` (`sharedSingletonReady: true`, `extraArtifactRequests: 0`).
  - Security smoke test (XSS + remote Markdown image + `javascript:` link): `xssExecuted: false`, `renderedImgs: 0`, `badLinks: 0`, `hasDisabledPlaceholder: true`, `externalRequestsDuringSecTest: 0`.
  - `consoleErrors: []`, `pageErrors: []`, `externalRequests: []`, `notFoundUrls: []`.
- Clean production static build (`npm run build` without local artifact env): **PASS** (`11/11` static pages).
  - Zero `"/artifacts"` hits in `web/out/_next/`.
  - Largest file in `web/out/`: `ort-wasm-simd-threaded.wasm` = `14.161 MiB` (`14,848,852` B, `< 25 MiB` Cloudflare Pages limit).
- Unmodified ONNX artifact hashes verified:
  - `model_kv_fp32_exp.onnx`: `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90`
  - `model_fp32.onnx`: `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6`

## 9. Compatibility Confirmation

- Next.js App Router + `output: "export"` + `trailingSlash: true` + `images: { unoptimized: true }`: **Compatible & verified**.
- React `19.1.1` / `react-dom@19.1.1`: **Compatible** (matches `next@15.5.31` peer range).
- Tailwind CSS `4.1.18` + `@tailwindcss/postcss@4.1.18` + `postcss@8.5.35`: **Compatible & verified** (0 layout overflow, styles rendered cleanly).
- Canonical Phase 2C worker, tokenizer, loader, release config, and `.onnx` artifacts: **Untouched & verified**.

## 10. Exact Modified / Added Files (Phase 3.1)

- Modified: `web/package.json`
- Regenerated: `web/package-lock.json`
- Rebuilt outputs (untracked): `web/.next/`, `web/out/`, `web/public/worker.js`, `web/public/ort/`
- Added report: `docs/GEN0_PHASE3_1_DEPENDENCY_SECURITY_REPORT.md`

No source files under `web/src/`, `nexus/`, `STAGE6A_ACCURACY_AUDIT/`, or existing reports were modified.

## 11. Exact Git Status

- Branch `main`, HEAD `38bbc9e0496a6af5cf2d9372967dcd037beff45c`.
- Zero commits, pushes, tags, uploads, or deployments performed.
- All pre-existing modified/untracked files preserved (including `STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py`).

## 12. Recommended Next Step

Await explicit user approval before:
1. Updating `.gitignore` (to exclude `web/.next/`, `web/out/`, `web/public/worker.js`, `web/public/ort/`, `web/tsconfig.tsbuildinfo`) and committing/pushing Phase 0–3.1 changes.
2. Optionally revisiting `esbuild@0.28.x` in a dedicated tooling bump if desired (low priority since `serve()` is unused).
3. Proceeding to Gate 3 (Hugging Face artifact upload + pinning immutable revision URL) and Cloudflare Pages deployment with live CSP/CORS/HF redirect header verification.
