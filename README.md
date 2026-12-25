# NEXUS-LLM

**NEXUS-LLM** is an independent, educational small language model trained from scratch in PyTorch (`nexus-20m`, `17,465,088` parameters) with a custom 8,000-token ByteLevel BPE tokenizer and a client-side browser inference interface built with Next.js, React, TypeScript, Tailwind CSS 4, and ONNX Runtime Web (WASM SIMD KV cache).

> **Experimental Research Notice:** NEXUS Gen-0 v0.1 uses the provisional `Exp-1b` checkpoint. It does **not** call external LLM APIs, does **not** use pretrained weights, and is **not** a general-purpose assistant. Genuine multi-step arithmetic solving on `gsm8k_test[:100]` is **0/100**, and outputs may be inaccurate, incomplete, or repetitive. Every evaluation finding—including negative results—is published openly.

## Current Status (Gen-0 v0.1)

- **Model & Export:** `Exp-1b` (`17,465,088` params, FP32 KV-cache ONNX `78.40 MiB` + stateless fallback `78.69 MiB`) validated locally in Python and desktop Chrome (`8/8` exact greedy parity).
- **Web Application (`web/`):** Phase 3.2 neutral monochrome UI approved locally; Next.js `15.5.31` static export (`output: "export"`), zero model preload, WebCrypto SHA-256 verification before ONNX initialization, IndexedDB display-only history, single-turn prompt isolation.
- **Dependency Security:** `npm audit --omit=dev` reports **0 vulnerabilities** (`1` low dev-only `esbuild` advisory documented in [`docs/archive/phases/GEN0_PHASE3_1_DEPENDENCY_SECURITY_REPORT.md`](docs/archive/phases/GEN0_PHASE3_1_DEPENDENCY_SECURITY_REPORT.md)).
- **Release Gate:** Frontend is live on Cloudflare Workers Static Assets (`https://nexus-llm.sahilgaund42.workers.dev/`); public Hugging Face model upload and immutable 40-char revision pinning are not yet executed (`Awaiting release`).

## Repository Layout

- `configs/` — YAML model and training configurations (`nexus-5m`, `nexus-20m`).
- `nexus/` — Core Python package (`model`, `data`, `training`, `evaluation`, `inference`, `export`).
- `tokenizer/` — Custom BPE tokenizer training scripts and metadata.
- `scripts/` — CLI utilities for environment checks, validation, and diagnostics.
- `tests/` — Python `pytest` suite (`pytest`) and export parity checks.
- `notebooks/` — Google Colab training and evaluation runbook.
- `web/` — Next.js App Router static site (`/` Chat, `/playground/`, `/research/`, `/benchmarks/`, `/architecture/`, `/docs/`, `/about/`) + canonical Phase 2C Web Worker (`src/inference/`).
- `experiments/` — Logged run metadata and archived manifest excerpts (no checkpoints).
- `STAGE6A_ACCURACY_AUDIT/` — Diagnostic benchmark runner & evidence (retained at root; referenced directly by scripts/tests).
- `docs/` — Active reference docs, plus `licensing/`, `experiments/`, and `archive/`.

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

## Documentation

| Area | Files |
| --- | --- |
| **Core specs & architecture** | [`PRODUCT_SPEC.md`](docs/PRODUCT_SPEC.md) · [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md) · [`UI_DESIGN_SPEC.md`](docs/UI_DESIGN_SPEC.md) |
| **Security, data & notices** | [`SECURITY_PRIVACY.md`](docs/SECURITY_PRIVACY.md) · [`DATA_CARD.md`](docs/DATA_CARD.md) · [`THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) |
| **Release & governance** | [`GEN0_INDEPENDENT_RELEASE_RECORD.md`](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md) · [`GEN0_RELEASE_CHECKLIST.md`](docs/GEN0_RELEASE_CHECKLIST.md) |
| **Experiments & benchmarks** | [`EXPERIMENT_COMPARISON.md`](docs/experiments/EXPERIMENT_COMPARISON.md) · [`EXPERIMENT_LOG.md`](docs/experiments/EXPERIMENT_LOG.md) · [`exp0/`](docs/experiments/exp0/) · [`exp1a/`](docs/experiments/exp1a/) · [`exp1b/`](docs/experiments/exp1b/) · [`exp1c/`](docs/experiments/exp1c/) |
| **Licensing & provenance audits** | [`DATASET_LICENSE_AUDIT_3_3_1.md`](docs/licensing/DATASET_LICENSE_AUDIT_3_3_1.md) · [`LICENSE_REMEDIATION_3_3_2.md`](docs/licensing/LICENSE_REMEDIATION_3_3_2.md) · [`PROVENANCE_RECOVERY_3_3_3.md`](docs/licensing/PROVENANCE_RECOVERY_3_3_3.md) · [`ATTRIBUTION_NOTICE_AUDIT_3_3_4.md`](docs/licensing/ATTRIBUTION_NOTICE_AUDIT_3_3_4.md) |
| **Historical archive** | [`docs/archive/`](docs/archive/) (`spec_v0/`, `audits/`, `phases/`, legacy 5M card & superseded sign-off) |

## Artifact Integrity & Licensing

- **Source code:** Licensed under the [MIT License](LICENSE).
- **Third-party packages:** Summarized in [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).
- **Dataset licenses & caveats:** Full attribution notices are documented in [`docs/DATA_CARD.md`](docs/DATA_CARD.md) and [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) (`Cosmopedia` `Apache-2.0`, `FineWeb-Edu` `ODC-By-1.0` + Common Crawl ToU, `SmolTalk:smol-magpie-ultra` `Apache-2.0` [synthetic via Meta `Llama-3.1-405B-Instruct`, **Built with Llama**], `GSM8K` `MIT`; zero `Simple English Wikipedia`). Weight redistribution remains **`UNVERIFIED`** due to unpinned historical HF dataset SHAs (`revision: null`), Llama 3.1 Section `1.b.i` transitive naming uncertainty, and Common Crawl third-party webpage / Section 9 terms.
- **Model & tokenizer digests:** App-pinned in `web/src/config/releaseArtifacts.ts` and verified via WebCrypto SHA-256 before initialization. Checkpoints (`.pt`), ONNX files (`.onnx`), and raw datasets (`.bin`, `.jsonl`) are excluded from Git.
