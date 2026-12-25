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

## 3. Training & Evaluation Dataset Notices (Gen-0 v0.1 / `Exp-1b`)

> **Notice status:** Dataset identities, published licenses, and manifests are verified. Legal interpretation of Meta Llama 3.1 Section `1.b.i` transitive naming and Common Crawl third-party webpage rights / Section 9 indemnification remains unresolved (`UNVERIFIED` / `REQUIRES LEGAL REVIEW`). All four dataset streams used `revision: null` at Gen-0 training time; historical 40-char HF commit SHAs cannot be retroactively verified. Gen-0 `Exp-1b` contains **zero** `wikimedia/wikipedia` (`CC-BY-SA-3.0 / GFDL`) data.

- **Cosmopedia** (`HuggingFaceTB/cosmopedia`: `openstax` [excl. `young_children`], `khanacademy`, `auto_math_text`)
  - Source: https://huggingface.co/datasets/HuggingFaceTB/cosmopedia
  - License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
  - Synthetic educational corpus generated via `Mixtral-8x7B-Instruct-v0.1` from educational seed outlines. Authors: Loubna Ben Allal, Anton Lozhkov, Guilherme Penedo, Thomas Wolf, Leandro von Werra (2024). Accessed: `2026-12-06` (HF commit SHA unpinned).

- **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`: `sample-10BT`, `score >= 3.5`)
  - Contains information from FineWeb-Edu (`doi:10.57967/hf/2497`), which is made available under the Open Data Commons Attribution License (`ODC-By-1.0`, https://opendatacommons.org/licenses/by/1.0/).
  - Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
  - Authors: Anton Lozhkov, Loubna Ben Allal, Leandro von Werra, Thomas Wolf (2024).
  - Subject to Common Crawl Terms of Use (https://commoncrawl.org/terms-of-use), including Section 9 indemnification terms for AI/ML systems and generated content. Underlying third-party webpages remain subject to their respective copyright owners' rights. Accessed: `2026-12-06` (HF commit SHA unpinned).

- **SmolTalk — `smol-magpie-ultra`** (`HuggingFaceTB/smoltalk`)
  - Source: https://huggingface.co/datasets/HuggingFaceTB/smoltalk
  - Dataset License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
  - Authors: Loubna Ben Allal et al., *SmolLM2* (`arXiv:2502.02737`, 2025).
  - Origin Disclosure: Synthetically generated via Magpie using Meta `Llama-3.1-405B-Instruct`. **Built with Llama.** Upstream model license reference: Meta Llama 3.1 Community License Agreement (July 23, 2024), https://www.llama.com/llama3_1/license/. Transitive applicability of Section `1.b.i`'s model-naming sentence to downstream models trained on a third-party `Apache-2.0` dataset remains unresolved (`REQUIRES LEGAL REVIEW`). Accessed: `2026-12-13` (HF commit SHA unpinned).

- **GSM8K** (`openai/gsm8k`: `main`)
  - Source: https://huggingface.co/datasets/openai/gsm8k (upstream: https://github.com/openai/grade-school-math)
  - License: MIT License — Copyright (c) 2021 OpenAI (https://opensource.org/license/mit).
  - Accessed: `2026-12-13` (HF commit SHA unpinned).

## 4. Python Toolchain

Core Python dependencies (`torch`, `tokenizers`, `datasets`, `numpy`, `pyyaml`, `pytest`, `ruff`) are declared in `pyproject.toml` and `uv.lock`; they are not distributed inside `web/out/`.
