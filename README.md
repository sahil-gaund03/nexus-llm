# NEXUS-LLM

**NEXUS-LLM** is an independent, educational small language model trained from scratch in PyTorch (`nexus-20m`, `17,465,088` parameters) with a custom 8,000-token ByteLevel BPE tokenizer and a client-side browser inference interface built with Next.js, React, TypeScript, Tailwind CSS 4, and ONNX Runtime Web (WASM SIMD KV cache).

> **Experimental Research Notice:** NEXUS Gen-0 v0.1 uses the provisional `Exp-1b` checkpoint. It does **not** call external LLM APIs, does **not** use pretrained weights, and is **not** a general-purpose assistant. Genuine multi-step arithmetic solving on `gsm8k_test[:100]` is **0/100**, and outputs may be inaccurate, incomplete, or repetitive. Every evaluation finding—including negative results—is published openly.

## Current Status (Gen-0 v0.1)

- **Model & Export:** `Exp-1b` (`17,465,088` params, FP32 KV-cache ONNX `78.40 MiB` + stateless fallback `78.69 MiB`) validated locally in Python and desktop Chrome (`8/8` exact greedy parity).
- **Web Application (`web/`):** Phase 3.2 neutral monochrome UI approved locally; Next.js `15.5.31` static export (`output: "export"`), zero model preload, WebCrypto SHA-256 verification before ONNX initialization, IndexedDB display-only history, single-turn prompt isolation.
- **Dependency Security:** `npm audit --omit=dev` reports **0 vulnerabilities** (`1` low dev-only `esbuild` advisory documented in `docs/GEN0_PHASE3_1_DEPENDENCY_SECURITY_REPORT.md`).
- **Release Gate:** Public Hugging Face artifact upload, immutable 40-char revision URL pinning, and Cloudflare Pages deployment have **not** been executed yet.

## Repository Layout

- `configs/` — YAML model and training configurations (`nexus-5m`, `nexus-20m`).
- `nexus/` — Core Python package (`model`, `data`, `training`, `evaluation`, `inference`, `export`).
- `tokenizer/` — Custom BPE tokenizer training scripts and metadata.
- `scripts/` — CLI utilities for environment checks, validation, and diagnostics.
- `tests/` — Python `pytest` suite (`pytest`) and export parity checks.
- `notebooks/` — Google Colab training and evaluation runbook.
- `web/` — Next.js App Router static site (`/` Chat, `/playground/`, `/research/`, `/benchmarks/`, `/architecture/`, `/docs/`, `/about/`) + canonical Phase 2C Web Worker (`src/inference/`).
- `docs/` — Architecture, security/privacy, UI audit, evaluation, dependency audit, and release-readiness reports.
- `experiments/` — Logged run metadata (no checkpoints).

## Local Development

### Python Environment

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (or `venv` + `pip`).

```powershell
uv sync
uv run python scripts/check_env.py
uv run pytest
```

### Web Application (`web/`)

Requires Node.js 20.9+ (verified on Node `26.13.1`).

```powershell
cd web
npm ci

# Typecheck, bundle canonical worker + WASM, and verify tokenizer parity
npm run typecheck
npm run build:worker
npm run test:tokenizer

# Development server (unpinned builds display an artifact-availability notice)
npm run dev

# Production static export (outputs to web/out/)
npm run build
```

For local end-to-end inference testing against locally exported ONNX artifacts, set `NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE=/artifacts` strictly at build time (never commit hardcoded local paths or unverified URLs).

## Key Documentation

- Product spec: [`NEXUS_GEN0_PRODUCT_SPEC.md`](NEXUS_GEN0_PRODUCT_SPEC.md)
- Technical architecture: [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md)
- Security & privacy: [`docs/SECURITY_PRIVACY.md`](docs/SECURITY_PRIVACY.md)
- Third-party notices: [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md)
- Data card: [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- Independent release record: [`docs/GEN0_INDEPENDENT_RELEASE_RECORD.md`](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md)
- Dependency security audit: [`docs/GEN0_PHASE3_1_DEPENDENCY_SECURITY_REPORT.md`](docs/GEN0_PHASE3_1_DEPENDENCY_SECURITY_REPORT.md)
- UI redesign & audit: [`docs/GEN0_PHASE3_2_UI_REDESIGN_REPORT.md`](docs/GEN0_PHASE3_2_UI_REDESIGN_REPORT.md)
- System prompt evaluation: [`docs/GEN0_SYSTEM_PROMPT_EVALUATION.md`](docs/GEN0_SYSTEM_PROMPT_EVALUATION.md)
- Release checklist: [`docs/GEN0_RELEASE_CHECKLIST.md`](docs/GEN0_RELEASE_CHECKLIST.md)

## Artifact Integrity & Licensing

- **Source code:** Licensed under the [MIT License](LICENSE).
- **Third-party packages:** Summarized in [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).
- **Dataset licenses & caveats:** Full attribution notices are documented in [`docs/DATA_CARD.md`](docs/DATA_CARD.md) and [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) (`Cosmopedia` `Apache-2.0`, `FineWeb-Edu` `ODC-By-1.0` + Common Crawl ToU, `SmolTalk:smol-magpie-ultra` `Apache-2.0` [synthetic via Meta `Llama-3.1-405B-Instruct`, **Built with Llama**], `GSM8K` `MIT`; zero `Simple English Wikipedia`). Weight redistribution remains **`UNVERIFIED`** due to unpinned historical HF dataset SHAs (`revision: null`), Llama 3.1 Section `1.b.i` transitive naming uncertainty, and Common Crawl third-party webpage / Section 9 terms.
- **Model & tokenizer digests:** App-pinned in `web/src/config/releaseArtifacts.ts` and verified via WebCrypto SHA-256 before initialization. Checkpoints (`.pt`), ONNX files (`.onnx`), and raw datasets (`.bin`, `.jsonl`) are excluded from Git.
