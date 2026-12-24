# Third-Party Notices — NEXUS Gen-0 v0.1

Generated from `web/package-lock.json` on 2026-12-24 (`205` audited packages; `284` total lockfile entries including optional platform binaries).

---

## 1. Direct Frontend Dependencies (`web/package.json`)

| Package | Version | Scope | License |
| --- | --- | --- | --- |
| `@tailwindcss/postcss` | `4.1.18` | Build / CSS | `MIT` |
| `lucide-react` | `0.542.0` | Runtime UI icons | `ISC` |
| `next` | `15.5.31` | Framework / static export | `MIT` |
| `onnxruntime-web` | `1.31.1` | Runtime WASM inference | `MIT` |
| `postcss` | `8.5.35` | Build / CSS | `MIT` |
| `react` | `19.1.1` | Runtime UI | `MIT` |
| `react-dom` | `19.1.1` | Runtime UI | `MIT` |
| `react-markdown` | `10.1.0` | Runtime Markdown | `MIT` |
| `recharts` | `3.2.1` | Runtime charts | `MIT` |
| `remark-gfm` | `4.0.1` | Runtime GFM tables | `MIT` |
| `tailwindcss` | `4.1.18` | Build / CSS | `MIT` |
| `@types/node` | `24.0.0` | Dev | `MIT` |
| `@types/react` | `19.1.12` | Dev | `MIT` |
| `@types/react-dom` | `19.1.9` | Dev | `MIT` |
| `esbuild` | `0.27.3` | Dev / worker bundler | `MIT` |
| `playwright-core` | `1.58.2` | Dev / browser QA | `Apache-2.0` |
| `typescript` | `5.9.3` | Dev | `Apache-2.0` |

## 2. Full Lockfile License Distribution

| SPDX Expression | Count | Notes |
| --- | ---: | --- |
| `MIT` | `206` | Permissive |
| `Apache-2.0` | `19` | Permissive |
| `ISC` | `16` | Permissive |
| `BSD-3-Clause` | `12` | Permissive |
| `MPL-2.0` | `12` | `lightningcss@1.30.2` + optional platform binaries (build-time CSS only, not modified) |
| `LGPL-3.0-or-later` | `10` | Optional `@img/sharp-libvips-*` binaries (build-time optional dep of `next`, not bundled in `web/out/`) |
| `Apache-2.0 AND LGPL-3.0-or-later` | `3` | Optional `@img/sharp-win32-*` binaries |
| `Apache-2.0 AND LGPL-3.0-or-later AND MIT` | `1` | Optional `@img/sharp-wasm32@0.35.6` |
| `CC-BY-4.0` | `1` | `caniuse-lite@1.0.30001835` (browser support data; attribution required if redistributed) |
| `BlueOak-1.0.0` | `1` | `graceful-fs@4.2.12` |
| `0BSD` | `1` | Permissive |
| `MIT AND ISC AND BSD-3-Clause` | `1` | Permissive |

- Zero `UNKNOWN`, `UNLICENSED`, `GPL`, `AGPL`, `SSPL`, or `Proprietary` packages detected in `web/package-lock.json`.
- Note: Optional `LGPL-3.0-or-later` `sharp`/`libvips` binaries are **not** shipped inside the static Cloudflare Pages bundle (`web/out/`).

## 3. Training & Evaluation Datasets (Pending Verification)

Exact upstream license compliance, attribution notices, and redistribution terms for dataset revisions used in Stage-1 and `Exp-1b` (`HuggingFaceTB/cosmopedia`, `HuggingFaceFW/fineweb-edu`, `HuggingFaceTB/smoltalk`, `openai/gsm8k`) remain **pending verification**. Do not assert blanket licenses or redistribute model weights publicly until dataset licensing is formally verified.

## 4. Python Toolchain

Core Python dependencies (`torch`, `tokenizers`, `datasets`, `numpy`, `pyyaml`, `pytest`, `ruff`) are declared in `pyproject.toml` and `uv.lock`; they are not distributed inside `web/out/`.
