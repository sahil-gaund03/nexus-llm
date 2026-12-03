# NEXUS-LLM

**NEXUS-LLM** is an educational-domain, decoder-only Transformer language model built and trained completely from random initialization in PyTorch, with a custom BPE tokenizer and a browser-based inference prototype (React + TypeScript + ONNX Runtime Web).

> **Project Reality & Scope:** NEXUS-LLM is a small educational ML systems engineering project (primary target: `NEXUS-5M`, ~5M parameters provisional). It does **not** load pretrained weights, does **not** call external LLM APIs, and is not intended to compete with frontier models.

## Current Status

- **Milestone 0:** Completed & approved (specification review and environment audit).
- **Milestone 1:** In progress (repository skeleton, pinned tooling, configuration validation, CI).
- **Model Training:** Not started yet (no metrics or trained checkpoints exist yet).

## Repository Layout

- `configs/` — Versioned YAML configurations for model architectures and training runs.
- `nexus/` — Core Python package (`model`, `data`, `training`, `evaluation`, `export`).
- `tokenizer/` — Custom BPE tokenizer training scripts and metadata.
- `scripts/` — Lightweight CLI utilities (environment checks, parameter counting, smoke tests).
- `tests/` — Unit and integration test suite (`pytest`).
- `notebooks/` — Google Colab training and export runbook (added in Milestone 4).
- `docs/` — Architecture notes, data card, model card, and experiment log.
- `experiments/` — Small run manifests and committed evaluation logs (no checkpoints).
- `web/` — Custom React + TypeScript + Vite + Tailwind website (added in Milestones 6–7).

## Local Setup (Lightweight CPU Environment)

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (or `venv` + `pip`).

```powershell
# Create virtual environment and install pinned dependencies
uv sync

# Run environment & config check
uv run python scripts/check_env.py

# Run tests and linter
uv run pytest
uv run ruff check .
```

## License & Attribution

- Source code in this repository is licensed under the [MIT License](LICENSE).
- Any future dataset usage and derived model artifacts are subject to the upstream corpus license and attribution requirements documented in `docs/DATA_CARD.md` and `docs/MODEL_CARD.md`.
