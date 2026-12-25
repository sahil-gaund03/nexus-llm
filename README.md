<div align="center">

# NEXUS-LLM

### A small language model trained from scratch and built for in-browser inference

`17,465,088 parameters` · `decoder-only Transformer` · `8,000-token ByteLevel BPE` · `512-token context`

**[Live website](https://nexus-llm.sahilgaund42.workers.dev/)** · **[Research and documentation](#documentation)** · **[Source repository](https://github.com/sahil-gaund03/nexus-llm)**

</div>

**NEXUS-LLM** is an independently built small language model (SLM) and an end-to-end "LLM from scratch" engineering project. It is a 17.5M-parameter decoder-only Transformer written and trained in PyTorch from random initialization, with its own ByteLevel BPE tokenizer. The trained model is exported to ONNX and designed for browser-based inference with ONNX Runtime Web: tokenization, sampling and generation run in a Web Worker on the visitor's device, with no inference server. The repository publishes its experiment reports, including the negative results.

> **Experimental research model.** NEXUS Gen-0 is not a general-purpose assistant and is not comparable to GPT-, Llama- or other large-model-class systems. On the first 100 GSM8K test problems it solves **0/100** genuinely. Outputs are frequently repetitive, inaccurate or off-topic. See [Evaluation and limitations](#evaluation-and-limitations).

## Contents

[Project status](#project-status) · [What is NEXUS?](#what-is-nexus) · [Key features](#key-features) · [Live demo](#live-demo) · [Model specifications](#model-specifications) · [Architecture](#architecture) · [Research and training](#research-and-training) · [Evaluation and limitations](#evaluation-and-limitations) · [Technology stack](#technology-stack) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Documentation](#documentation) · [Privacy and security](#privacy-and-security) · [Datasets, attribution and licensing](#datasets-attribution-and-licensing) · [Roadmap](#roadmap) · [Contributing](#contributing) · [License and credits](#license-and-credits) · [Author](#author)

## Project status

Snapshot of the repository at commit `e379d1d` (25 December 2026). Items without repository evidence are marked **Not verified** rather than assumed.

| Area | Status | Evidence |
| --- | --- | --- |
| Model training | ✅ Done: Stage-1 pretraining plus several SFT experiments | [Experiment log](docs/experiments/EXPERIMENT_LOG.md), [experiment comparison](docs/experiments/EXPERIMENT_COMPARISON.md) |
| Experimental checkpoint | ⚠️ `Exp-1b` selected as the Gen-0 candidate; experimental quality only | [Release record](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md). The `.pt` checkpoint is not in Git. |
| ONNX export | ✅ FP32 stateless and KV-cache graphs; PyTorch/ONNX parity recorded | [Export validation](docs/archive/phases/GEN0_EXPORT_VALIDATION_REPORT.md), [KV-cache report](docs/archive/phases/GEN0_PHASE2B_KV_CACHE_REPORT.md) |
| Browser inference code | ✅ Implemented (Web Worker, ONNX Runtime Web, SHA-256 verification). Desktop Chrome is the documented test target. | [`web/src/inference/`](web/src/inference/) |
| Website deployment | ✅ Static site deployed on Cloudflare Workers Static Assets | [Live site](https://nexus-llm.sahilgaund42.workers.dev/), [`web/wrangler.jsonc`](web/wrangler.jsonc) |
| Hugging Face model hosting | ⏳ Pending. Upload and revision pinning are unchecked in the release record. | [Release record §4](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md) |
| End-to-end live inference on the production site | **Not verified** | No production verification is recorded in the repository |
| Model-weight redistribution | ⚠️ Legal status **`UNVERIFIED`** | [Release record §3](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md) |

**Remaining release tasks** (from the [release record](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md)):

- [ ] Separate owner go-ahead for public Hugging Face upload.
- [ ] Upload the ONNX model, tokenizer, config, manifest and model card.
- [ ] Pin an immutable 40-character Hugging Face commit SHA in the website build and redeploy.
- [ ] Verify browser download, SHA-256 verification and CORS/redirect behavior on the live origin, then enable and verify a CSP.
- [ ] Test desktop Firefox and Safari and physical mobile devices, or document Chrome desktop as the only verified target.

## What is NEXUS?

NEXUS is a personal, independent engineering and research project that covers the whole small-model pipeline in one repository: data preparation, tokenizer training, pretraining, supervised fine-tuning, evaluation, ONNX export, and a browser application that runs the model client-side.

- **Trained from random initialization.** No pretrained weights are used for the model.
- **Its own tokenizer.** An 8,000-token ByteLevel BPE vocabulary trained for this project.
- **Browser-side inference.** The website is a static app. The model, once released, runs in the visitor's browser. There is no NEXUS inference backend and no external LLM fallback.
- **Transparent evaluation.** Failed experiments and weak results are kept in the documentation, and the website's research and benchmark pages draw on the same recorded data.

## Key features

| Capability | Status | Where |
| --- | --- | --- |
| Custom decoder-only Transformer (pre-norm, learned positions, tied embeddings) | ✅ Implemented | [`nexus/model/`](nexus/model/) |
| ByteLevel BPE tokenizer trained from scratch | ✅ Implemented | [`tokenizer/train_tokenizer.py`](tokenizer/train_tokenizer.py) |
| PyTorch training pipeline (checkpoint/resume, LR schedule, fp16/bf16 on GPU) | ✅ Implemented | [`nexus/training/`](nexus/training/), [`scripts/run_training.py`](scripts/run_training.py) |
| Supervised fine-tuning data pipeline and experiments | ✅ Implemented | [`nexus/data/sft.py`](nexus/data/sft.py), [`scripts/prepare_sft.py`](scripts/prepare_sft.py) |
| FP32 ONNX export, stateless and KV-cache variants | ✅ Implemented | [`nexus/export/`](nexus/export/) |
| KV-cache autoregressive generation in the browser | ✅ Implemented | [`web/src/inference/worker.ts`](web/src/inference/worker.ts) |
| ONNX Runtime Web (single-thread SIMD WebAssembly) in a Web Worker | ✅ Implemented | [`web/src/inference/`](web/src/inference/) |
| SHA-256 verification of model and tokenizer before initialization | ✅ Implemented | [`web/src/inference/loader.ts`](web/src/inference/loader.ts), [`releaseArtifacts.ts`](web/src/config/releaseArtifacts.ts) |
| Conversation history stored locally (IndexedDB, display only) | ✅ Implemented | [`web/src/storage/chatDb.ts`](web/src/storage/chatDb.ts) |
| Chat, playground, research, benchmarks, architecture and docs pages | ✅ Implemented | [`web/src/app/`](web/src/app/) |
| No external LLM inference API | ✅ By design: the only network fetches in the app code load model artifacts | [Security and privacy](docs/SECURITY_PRIVACY.md) |
| Public model hosting on Hugging Face | ⏳ Planned, not completed | [Release record](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md) |
| Verified Content-Security-Policy | ⏳ Planned. A draft exists but is commented out in [`web/public/_headers`](web/public/_headers). | [`web/public/_headers`](web/public/_headers) |
| FP16/INT8 quantization, WebGPU, mobile support | ⏳ Not implemented or not verified | [Release checklist](docs/GEN0_RELEASE_CHECKLIST.md) |

## Live demo

**Website:** <https://nexus-llm.sahilgaund42.workers.dev/>

What a visitor can access today:

- The static site: chat interface, playground, and the research, benchmarks, architecture, docs and about pages.
- The documented limitations, sampling defaults and privacy notes.

What is **not** confirmed: that model artifacts are publicly downloadable, or that model inference works end to end on the production origin. Hugging Face hosting is recorded as pending, and no production verification is recorded. This README will not claim live inference until that is verified.

How loading is designed to work once a release is configured:

1. The site build is given a Hugging Face repository and an immutable 40-character commit SHA (`NEXT_PUBLIC_NEXUS_HF_REPO`, `NEXT_PUBLIC_NEXUS_HF_REVISION`). See [`web/.env.example`](web/.env.example).
2. Nothing is downloaded on page load. The visitor clicks **Load NEXUS**.
3. The worker downloads the ONNX model (about 78.4 MiB) and tokenizer, checks their SHA-256 digests against values compiled into the app, and only then starts ONNX Runtime Web.
4. If no artifact source is configured in a build, the button reads **Awaiting release** and is disabled. The app does not fall back to any external model.

Inference needs a browser with WebAssembly (SIMD), Web Workers and enough memory for the model. Desktop Chrome is the documented test target. Other browsers and mobile devices are not verified.

## Model specifications

All values below were checked against [`configs/model_nexus_20m.yaml`](configs/model_nexus_20m.yaml), the model code, and `scripts/count_parameters.py`.

| Property | Value |
| --- | --- |
| Model | `nexus-20m` (Gen-0 candidate: `Exp-1b`, run `exp1b_curated_sft_run`) |
| Parameters | `17,465,088` (embeddings `3,268,608` + blocks `14,195,712` + final norm `768`) |
| Architecture | Decoder-only causal Transformer, pre-norm, GELU, LayerNorm, dropout 0.1 |
| Layers / heads | 8 layers, 6 attention heads (head dimension 64) |
| Hidden / FFN dimension | 384 / 1536 |
| Vocabulary | 8,000 (special IDs: pad 0, unk 1, bos 2, eos 3) |
| Context length | 512 tokens |
| Positions / embeddings | Learned absolute positions; input and output embeddings tied |
| Tokenizer | ByteLevel BPE trained by `tokenizer/train_tokenizer.py`; browser port `NexusByteLevelTokenizer` |
| Training framework | PyTorch 2.6.0 |
| Browser runtime | ONNX Runtime Web 1.31.1 (WASM SIMD, single thread) |
| Browser artifact | FP32 KV-cache ONNX, `82,209,937` bytes (78.40 MiB); FP32 stateless fallback `82,515,843` bytes |
| Candidate checkpoint SHA-256 | `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872` |

Details: [model architecture](docs/ARCHITECTURE.md).

## Architecture

The pipeline, end to end:

1. **Dataset preparation.** Source corpora are filtered, deduplicated, sharded and recorded in manifests.
2. **Tokenization.** A ByteLevel BPE tokenizer with an 8,000-token vocabulary.
3. **Transformer pretraining.** Stage-1 next-token training from random initialization.
4. **Supervised fine-tuning.** Single-turn `Question: … Answer:` examples, initialized from the Stage-1 checkpoint.
5. **PyTorch checkpoint.** The `Exp-1b` `best_val.pt` (kept out of Git).
6. **FP32 ONNX export.** Opset 17, with a KV-cache graph for fast decoding.
7. **Browser artifact loading.** After the visitor clicks Load NEXUS, the worker downloads the files and caches them with the Cache API.
8. **SHA-256 verification.** WebCrypto digests are compared with values pinned in the app. A mismatch aborts loading.
9. **ONNX Runtime Web initialization.** Single-thread SIMD WebAssembly in a Web Worker.
10. **KV-cache autoregressive generation.** Prefill, then token-by-token decoding with a repetition-penalty sampler.

```mermaid
flowchart TB
    subgraph TRAIN["Training environment: Google Colab (Tesla T4)"]
        direction TB
        DATA["Dataset preparation<br/>Cosmopedia, FineWeb-Edu<br/>SmolTalk, GSM8K"] --> TOK["ByteLevel BPE tokenizer<br/>8,000 vocab"]
        TOK --> PRE["Stage-1 pretraining<br/>random init, PyTorch"]
        PRE --> SFT["Supervised fine-tuning<br/>Exp-1b candidate"]
        SFT --> CKPT["PyTorch checkpoint<br/>best_val.pt, kept out of Git"]
    end

    subgraph EXPORT["Model export and artifact hosting"]
        direction TB
        ONNX["FP32 ONNX export<br/>opset 17, KV-cache graph"]
        HOST[("Public artifact host<br/>Hugging Face Hub<br/>release pending")]
        ONNX --> HOST
    end

    subgraph STATIC["Static website hosting"]
        SITE["Cloudflare Workers Static Assets<br/>HTML, JS, worker, WASM<br/>no model inference"]
    end

    subgraph BROWSER["Visitor's browser"]
        direction TB
        UI["Next.js / React interface"]
        subgraph WORKER["Browser inference worker (Web Worker)"]
            direction TB
            DL["Download artifacts"] --> VER["SHA-256 check against<br/>app-pinned digests"]
            VER --> ORT["ONNX Runtime Web<br/>WASM SIMD, 1 thread"]
            ORT --> GEN["KV-cache generation<br/>and sampling"]
        end
        STORE[("Local browser storage<br/>IndexedDB chats, localStorage prefs<br/>Cache API artifacts")]
        UI <-->|"prompts and tokens"| WORKER
        UI --> STORE
        DL -.-> STORE
    end

    CKPT --> ONNX
    SITE -->|"serves the app"| UI
    HOST -->|"artifacts, after Load NEXUS"| DL
```

Cloudflare serves static files only. It does not run the model. Model artifacts are intended to come from a separate public host (Hugging Face Hub), and inference runs entirely in the visitor's browser. More detail: [technical architecture](docs/TECHNICAL_ARCHITECTURE.md).

## Research and training

Training runs were done on Google Colab (Tesla T4) and are recorded with git commit, dataset manifest hash, step count and loss in the [experiment log](docs/experiments/EXPERIMENT_LOG.md).

**Model scale-up.** The project started with a 5.27M-parameter `nexus-5m` (pilot and two main runs) and then moved to the 17.47M-parameter `nexus-20m` used for Gen-0.

**Stage-1 pretraining (`nexus-20m-stem-main`).** Random initialization, 18,000 steps, about 294.9M tokens seen, on a corpus of 52,012 training documents (54,104,334 tokens) from Cosmopedia and FineWeb-Edu. Best validation loss `2.9604` (perplexity `19.30`) on its own validation split; the run took about 2.0 hours on a T4.

**Supervised fine-tuning.** Three single-variable SFT ablations were all initialized from the same Stage-1 checkpoint and trained for 2,000 steps, with the same model and training configs:

| Experiment | Change | Outcome |
| --- | --- | --- |
| `Exp-1a` | Removed unverified BM25 retrieved-context examples | Better with verified context; closed-book weak; `2/100` GSM8K scored matches (accidental) |
| **`Exp-1b`** (Gen-0 candidate) | Curated SmolTalk subset, ≤50% token cap, canonical dedup, question-only decontamination | Best balanced closed-book baseline, notably on science; `2/100` scored matches (accidental) |
| `Exp-1c v2` | Preserved calculator annotations (with a currency fix) and added 3,000 math drills | Better math *step formatting*, but `0/5` held-out math and `0/100` GSM8K, a closed-book science regression (`0.3611 → 0.1389`), and template bleed into other prompts |

**Checkpoint selection.** `Exp-1b` was kept as the strongest balanced candidate after the controlled comparison ([Experiment comparison](docs/experiments/EXPERIMENT_COMPARISON.md)). A zero-training baseline run (`Exp-0`) preceded these experiments ([report](docs/experiments/exp0/EXP0_BASELINE_REPORT.md)). Selection is a relative judgment between weak models, not an endorsement of reliability.

**Reproducibility and provenance.**

- Each experiment records its dataset manifest hash, tokenizer SHA-256 and checkpoint SHA-256 ([manifests](experiments/manifests/), [experiment comparison](docs/experiments/EXPERIMENT_COMPARISON.md)).
- Checkpoints, ONNX files and raw datasets are excluded from Git, so a clone does not contain model weights.
- Hugging Face dataset revisions were **not pinned** during the historical runs (`revision: null`), so the exact upstream snapshots cannot be reconstructed.

## Evaluation and limitations

These results come from the repository's own evaluation harness and reports. They are **internal diagnostics, not standardized leaderboard scores.**

**GSM8K (`gsm8k_test[:100]`).** Genuine multi-step arithmetic solutions: **0 / 100**. `Exp-1a` and `Exp-1b` each scored `2/100` under exact-match, but item-level inspection showed every hit was an accidental echo or guess (for example `15 x 15 = 15`), not a computed solution. `Exp-1c v2` scored `0/100`.

**Baseline diagnostic of the Gen-0 candidate** (30 fixed questions, deterministic keyword rubric, greedy decoding with repetition penalty 1.12, 128 new tokens, the same defaults as the website):

| Metric | Result |
| --- | --- |
| Total score | **3.67 / 10** |
| Repetition-loop rate | **93%** |
| EOS (clean stop) rate | **7%** |
| Instruction-following category, instruction score | 0.20 / 2 |
| General-knowledge correctness | 0.00 / 2 |

On a separate held-out set of 60 questions, exact instruction compliance was `0/10` under every decoding setting tested. Other decoding settings (higher repetition penalty, n-gram blocking, sampling) change *how* the model fails, but none of them fixed wrong facts or reasoning ([decoding experiments](docs/archive/phases/GEN0_PHASE3_4_DECODING_EXPERIMENTS.md), [independent validation](docs/archive/phases/GEN0_PHASE3_4_1_DECODING_VALIDATION.md)). The website default was left unchanged.

<details>
<summary><b>Controlled comparison on the stage-6A diagnostic benchmark</b> (click to expand)</summary>

Closed-book "Mode A" (27 items), greedy decoding, repetition penalty 1.12. Heuristic scoring; validation splits differ per experiment, so only the rows below are comparable.

| Metric | `Exp-1a` | `Exp-1b` | `Exp-1c v2` |
| --- | ---: | ---: | ---: |
| Overall correctness | 0.1235 | 0.1636 | 0.1636 |
| Science correctness | 0.1389 | 0.3611 | 0.1389 |
| Math correctness (concept and steps) | 0.2500 | 0.2083 | 0.3750 |
| Exact-match math (5 items) | 0/5 | 0/5 | 0/5 |
| Exact instruction compliance (3 items) | 0/3 | 0/3 | 0/3 |
| GSM8K genuine solutions (100 items) | 0 | 0 | 0 |

Source: [experiment comparison](docs/experiments/EXPERIMENT_COMPARISON.md).

</details>

**Known limitations of NEXUS Gen-0:**

- **Repetition and degeneration.** Most outputs loop or fail to stop on their own within the token limit.
- **Hallucination and weak factual reliability.** The model gets basic facts wrong; it should never be used as a source of truth.
- **Weak instruction following.** It often ignores format constraints such as "say only the word YES".
- **No reliable reasoning or arithmetic.**
- **Small capacity.** 17.5M parameters, pretrained on a corpus of roughly 54M tokens and fine-tuned on a small SFT set.
- **Single-turn only.** Previous chat turns are not given to the model.
- **No safety tuning.** There is no RLHF, refusal training or content filtering.
- **Experimental checkpoint.** `Exp-1b` is a provisional research candidate, not a production model.

## Technology stack

| Category | Technologies |
| --- | --- |
| Model and ML | Python 3.12, PyTorch 2.6.0, NumPy, Hugging Face `tokenizers` (custom ByteLevel BPE), Hugging Face `datasets`, ONNX (`onnx` and `onnxruntime` for export and validation; not pinned in `pyproject.toml`) |
| Web | Next.js 15.5.31 (static export), React 19, TypeScript, Tailwind CSS 4, Recharts, `react-markdown` + `remark-gfm` |
| Inference | ONNX Runtime Web 1.31.1, Web Workers, WebAssembly SIMD (single thread), KV-cache decoding, WebCrypto SHA-256 |
| Infrastructure | Cloudflare Workers Static Assets (site hosting), Hugging Face Hub (planned model artifact hosting), GitHub (source) |
| Quality | `pytest`, `ruff`, `uv`, TypeScript `tsc --noEmit`, Playwright (browser QA scripts) |

Python versions are pinned in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock); frontend versions in [`web/package.json`](web/package.json) and [`web/package-lock.json`](web/package-lock.json).

## Repository structure

```text
nexus-llm/
├── nexus/                    # Core Python package
│   ├── model/                #   Transformer, attention, embeddings, config
│   ├── data/                 #   Cleaning, dedup, sharding, SFT data pipeline
│   ├── training/             #   Train loop, optimizer, scheduler, checkpoints
│   ├── evaluation/           #   Perplexity, generation, evaluation CLI
│   ├── export/               #   ONNX export (stateless, KV-cache) and validation
│   └── retrieval.py          #   BM25 retriever used by grounded evaluation modes
├── tokenizer/                # ByteLevel BPE tokenizer training
├── configs/                  # YAML model and training configs (nexus-5m, nexus-20m)
├── scripts/                  # CLI tools: training, SFT prep, validation, env checks
├── tests/                    # pytest suite
├── notebooks/                # Google Colab training runbook
├── experiments/              # Run logs and dataset manifest metadata (no checkpoints)
├── STAGE6A_ACCURACY_AUDIT/   # Diagnostic benchmark runner and audit reports
├── docs/                     # Specs, data card, security, release records
│   ├── experiments/          #   Exp-0, Exp-1a, Exp-1b, Exp-1c reports and comparison
│   ├── licensing/            #   Dataset licensing and provenance audits
│   └── archive/              #   Historical phase reports, audits, early specs
├── web/                      # Next.js static website and browser inference
│   ├── src/app/              #   Routes: /, /playground, /research, /benchmarks, /architecture, /docs, /about
│   ├── src/inference/        #   Web Worker, loader, tokenizer, sampler, prompt format
│   ├── src/config/           #   App-pinned artifact sizes and SHA-256 digests
│   ├── src/storage/          #   IndexedDB conversation storage
│   ├── src/data/verified/    #   Recorded metrics shown on research/benchmark pages
│   ├── scripts/              #   Worker bundling and browser QA scripts
│   └── wrangler.jsonc        #   Cloudflare Workers Static Assets config
├── .github/workflows/        # Python lint and test workflow
├── pyproject.toml            # Python project, pinned dependencies, pytest and ruff config
└── LICENSE                   # MIT (source code)
```

## Getting started

Cloning the repository does **not** download model checkpoints or ONNX artifacts. They are excluded from Git.

### 1. Python model development

Prerequisites: Python 3.12 or 3.13 (`.python-version` is 3.12) and [`uv`](https://docs.astral.sh/uv/). Run from the repository root.

```bash
uv sync
uv run python scripts/check_env.py
uv run python scripts/count_parameters.py --config configs/model_nexus_20m.yaml   # prints 17,465,088
uv run python scripts/run_smoke_test.py                                            # tiny CPU train/resume/eval/generate check
```

`requirements.txt` mirrors the pinned dependencies for Colab-style `pip` environments. Training and SFT commands are in [`scripts/run_training.py`](scripts/run_training.py) and [`scripts/prepare_sft.py`](scripts/prepare_sft.py); the full runs used Colab ([`notebooks/`](notebooks/)) and datasets that are not in this repository. Exporting to ONNX additionally needs `onnx` and `onnxruntime`, which are not in `pyproject.toml`.

### 2. Running the Python tests

```bash
uv run pytest
uv run ruff check .
```

On a fresh clone, the first `pytest` run can report `FileNotFoundError` errors while the configured `--basetemp` directory (`.pytest_cache/tmp`) does not exist yet. Re-running passes (observed: 56 passed, 1 skipped).

### 3. Web application development

Prerequisites: Node.js 20.9 or newer (the build and checks below were run on Node 22). Run from `web/`.

```bash
cd web
npm ci
npm run typecheck        # tsc --noEmit
npm run build:worker     # bundles the inference worker and copies WASM assets into web/public/
npm run dev              # development server
```

`npm run test:tokenizer` is a tokenizer parity test against Python golden vectors. It needs a local `tokenizer.json` and golden-vector file that are not in the repository; point `NEXUS_TOKENIZER_JSON` and `NEXUS_GOLDEN_VECTORS` at them.

### 4. Production static build

```bash
cd web
npm ci
npm run build            # static export to web/out/
```

The build is configured for Cloudflare Workers Static Assets (`web/wrangler.jsonc`, assets directory `./out`). A build without artifact settings produces a site whose model button reads **Awaiting release**.

### 5. Local inference testing

Only possible if you already have the exported artifacts, whose bytes must match the SHA-256 digests in [`web/src/config/releaseArtifacts.ts`](web/src/config/releaseArtifacts.ts) (`model_kv_fp32_exp.onnx` and `tokenizer.json`; `model_fp32.onnx` for the stateless fallback). Place them under `web/public/artifacts/` (Next.js serves `web/public/` from the site root) and set the base path at build time:

```bash
cd web
NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE=/artifacts npm run dev
```

On Windows PowerShell: `$env:NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE="/artifacts"; npm run dev`. Use this only for local testing. Do not commit artifacts or deploy a build with local paths.

## Documentation

| Topic | Document |
| --- | --- |
| Product specification | [`docs/PRODUCT_SPEC.md`](docs/PRODUCT_SPEC.md) |
| Model architecture | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Technical architecture | [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md) |
| UI design specification | [`docs/UI_DESIGN_SPEC.md`](docs/UI_DESIGN_SPEC.md) |
| Data card | [`docs/DATA_CARD.md`](docs/DATA_CARD.md) |
| Security and privacy | [`docs/SECURITY_PRIVACY.md`](docs/SECURITY_PRIVACY.md) |
| Third-party notices | [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) |
| Independent release record | [`docs/GEN0_INDEPENDENT_RELEASE_RECORD.md`](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md) |
| Release checklist | [`docs/GEN0_RELEASE_CHECKLIST.md`](docs/GEN0_RELEASE_CHECKLIST.md) |
| Experiment comparison and log | [`EXPERIMENT_COMPARISON.md`](docs/experiments/EXPERIMENT_COMPARISON.md) · [`EXPERIMENT_LOG.md`](docs/experiments/EXPERIMENT_LOG.md) |
| Experiment reports | [`exp0/`](docs/experiments/exp0/) · [`exp1a/`](docs/experiments/exp1a/) · [`exp1b/`](docs/experiments/exp1b/) · [`exp1c/`](docs/experiments/exp1c/) |
| Evaluation and export reports | [Baseline evaluation](docs/archive/phases/GEN0_PHASE3_4_BASELINE_EVALUATION.md) · [Decoding experiments](docs/archive/phases/GEN0_PHASE3_4_DECODING_EXPERIMENTS.md) · [ONNX export validation](docs/archive/phases/GEN0_EXPORT_VALIDATION_REPORT.md) · [Stage-6A audit summary](STAGE6A_ACCURACY_AUDIT/EXECUTIVE_SUMMARY.md) |
| Licensing and provenance audits | [`DATASET_LICENSE_AUDIT_3_3_1.md`](docs/licensing/DATASET_LICENSE_AUDIT_3_3_1.md) · [`LICENSE_REMEDIATION_3_3_2.md`](docs/licensing/LICENSE_REMEDIATION_3_3_2.md) · [`PROVENANCE_RECOVERY_3_3_3.md`](docs/licensing/PROVENANCE_RECOVERY_3_3_3.md) · [`ATTRIBUTION_NOTICE_AUDIT_3_3_4.md`](docs/licensing/ATTRIBUTION_NOTICE_AUDIT_3_3_4.md) |
| Historical archive | [`docs/archive/`](docs/archive/) |

Some design documents were written before implementation and may use planning language or earlier hosting names (for example "Cloudflare Pages"). The [release record](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md) and the code are the current references.

## Privacy and security

- **Inference runs in the visitor's browser.** Tokenization, prompt formatting, model execution and sampling happen in a Web Worker.
- **No NEXUS inference backend and no external LLM fallback.** If loading or generation fails, the app shows an error; it does not call another model service.
- **Prompts and completions are not intentionally sent to NEXUS or to any third-party inference service.** This is a design statement, not an absolute guarantee: browser extensions, compromised devices and browser profile sync are outside the app's control.
- **Local storage.** Conversations are stored in IndexedDB (display only), preferences in `localStorage`, and downloaded model files in the Cache API. These can be evicted or cleared, and are readable by anyone with access to the same browser profile.
- **Normal network metadata.** The website host and the model-artifact host still receive standard HTTP request information (such as IP address, user agent and requested URL).
- **Artifact integrity.** Model and tokenizer files are verified with SHA-256 against digests compiled into the app before use.

Full details and known gaps: [`docs/SECURITY_PRIVACY.md`](docs/SECURITY_PRIVACY.md).

## Datasets, attribution and licensing

> **Model-weight redistribution status: `UNVERIFIED`.** The MIT license covers this repository's source code. It does not automatically cover model weights or training datasets. The model is **not** claimed to be legally cleared.

Gen-0 (`Exp-1b`) used the following sources. Full notices and citations: [`docs/DATA_CARD.md`](docs/DATA_CARD.md) and [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).

| Dataset | Used for | Published license | Caveats |
| --- | --- | --- | --- |
| [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) (`openstax`, `khanacademy`, `auto_math_text`) | Stage-1 pretraining | Apache-2.0 | Synthetic text generated with Mixtral-8x7B-Instruct |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`, score ≥ 3.5) / Common Crawl | Stage-1 pretraining | ODC-By-1.0, plus Common Crawl Terms of Use | Underlying webpages keep their own copyrights; Common Crawl terms (Section 9) include AI/ML indemnification language. Requires legal review. |
| [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`smol-magpie-ultra` subset) | Supervised fine-tuning (49.65% of `Exp-1b` supervised train tokens) | Apache-2.0 | Synthetically generated with Meta Llama-3.1-405B-Instruct. **Built with Llama.** Whether the Llama 3.1 license's model-naming clause applies transitively is unresolved ([Llama 3.1 license](https://www.llama.com/llama3_1/license/)). |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`main`) | SFT (train split), decontamination and evaluation (test split) | MIT | Published under MIT; no additional caveat recorded |

Additional disclosures:

- **Dataset revisions were not pinned.** All four Hugging Face dataset streams ran with `revision: null` in December 2026. Exact upstream commit SHAs cannot be verified retroactively.
- **Open legal questions remain** for the Llama 3.1 attribution rules and for Common Crawl third-party content. They are tracked as `REQUIRES LEGAL REVIEW` in the [release record](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md).
- **No Wikipedia data** (CC-BY-SA / GFDL) is in the Gen-0 `Exp-1b` lineage; it appeared only in historical 5M experiments.
- This section is documentation, not legal advice.

## Roadmap

No dates are promised.

**Completed and verified (repository evidence)**

- [x] Custom Transformer, tokenizer and PyTorch training pipeline, with a passing Python test suite
- [x] Stage-1 pretraining and `Exp-0`, `Exp-1a`, `Exp-1b`, `Exp-1c v2` experiment reports
- [x] FP32 ONNX export (stateless and KV-cache) with recorded PyTorch/ONNX parity
- [x] Browser inference worker with SHA-256 verification and local conversation storage
- [x] Static website deployed on Cloudflare Workers Static Assets
- [x] Dataset provenance and attribution audits

**Currently pending** (from the [release record](docs/GEN0_INDEPENDENT_RELEASE_RECORD.md))

- [ ] Public Hugging Face upload and immutable revision pinning
- [ ] Live verification of model download, SHA-256 check, CORS/redirects and a verified CSP
- [ ] Cross-browser and mobile testing (or documenting Chrome desktop as the only verified target)
- [ ] Resolution of the `UNVERIFIED` legal items before any weight redistribution

**Future research** (candidate directions recorded in the [experiment comparison](docs/experiments/EXPERIMENT_COMPARISON.md), not commitments)

- [ ] Lower-learning-rate, fewer-epoch SFT calibration on the curated `Exp-1b` data mix
- [ ] Moving exact arithmetic out of next-token weights, for example to an external calculator tool at inference time
- [ ] Optional FP16/INT8 quantization and WebGPU, each requiring separate parity and quality validation

## Contributing

This is a small independent project; there is no formal contribution policy yet.

- **Explore the code:** start with [`nexus/model/`](nexus/model/), [`web/src/inference/`](web/src/inference/) and [Architecture](#architecture).
- **Reproduce supported tests:** `uv run pytest` and `uv run ruff check .` (Python), and `npm run typecheck` in `web/`. See [Getting started](#getting-started) for caveats.
- **Report bugs or suggest improvements:** open an issue on the [GitHub repository](https://github.com/sahil-gaund03/nexus-llm) with steps to reproduce, or the document and section you are questioning.
- **Submit a pull request:** keep changes focused and run the checks above first. A workflow that runs `ruff` and `pytest` is defined in [`.github/workflows/tests.yml`](.github/workflows/tests.yml). Changes to evaluation claims should cite their evidence in `docs/`.

## License and credits

- **Source code:** [MIT License](LICENSE), as applicable to this repository's source code.
- **Third-party packages and datasets:** see [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) and [`docs/DATA_CARD.md`](docs/DATA_CARD.md).
- **Model weights:** redistribution status is separate from the code license and is currently **`UNVERIFIED`**.

**Acknowledgements.** The authors of Cosmopedia, FineWeb-Edu and SmolTalk (Hugging Face), OpenAI for GSM8K, Meta for the Llama 3.1 models used to generate part of SmolTalk (**Built with Llama**), Common Crawl, and the maintainers of PyTorch, ONNX Runtime, Next.js, React and Tailwind CSS. Acknowledgement does not imply endorsement of this project.

## Author

GitHub: [@sahil-gaund03](https://github.com/sahil-gaund03)

Independent personal project; no institutional affiliation or sponsorship is claimed.
