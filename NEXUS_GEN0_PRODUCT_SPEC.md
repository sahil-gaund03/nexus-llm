# NEXUS Gen-0 v0.1 — Product & Website Specification

**Document type:** Product Requirements Document (PRD) + UX and technical direction  
**Status:** Design specification — implementation not yet authorized  
**Last updated:** 16 December 2026  
**Project:** NEXUS AI Lab  
**Release target:** Gen-0 / v0.1  
**Budget constraint:** Strict ₹0

---

## 1. Executive summary

NEXUS is an independently trained small language model and AI research project. Gen-0 v0.1 will present the real NEXUS model through a polished, ChatGPT-style chat-first website, supported by transparent research, architecture, benchmark, performance and documentation pages.

The first screen must feel like opening an AI chatbot: visitors land directly on the chat experience. Research and technical material remain easy to discover, but must not compete with the primary chat experience.

The actual NEXUS model must generate every answer. No external pretrained model, third-party LLM API, hidden fallback model or simulated response may be used.

The deployment target is browser-side inference with a static website and publicly hosted, version-pinned model artifacts. The visitor's device performs inference. The project must not require a paid API, paid GPU endpoint, permanent inference server or paid database.

**Important:** This document specifies the intended product. It does not authorize implementation, model export, training, checkpoint changes, Git commits, pushes or deployment.

## 2. Product vision and principles

### Vision

Build a small but genuine language model from scratch, make it usable through a public web interface, and expose enough technical evidence for visitors to understand how it was trained and how well it performs.

### Product principles

1. **Chat first:** The homepage opens directly into a chatbot-style experience.
2. **Authenticity:** Responses must come from the actual NEXUS checkpoint.
3. **Transparency:** Publish real training, evaluation and performance evidence, including failures.
4. **Local-first inference:** Run inference in the visitor's browser.
5. **Privacy by design:** Do not send prompts or conversation contents to a NEXUS inference backend.
6. **Honest capability claims:** NEXUS is experimental; do not market it as a ChatGPT competitor or reliable general-purpose assistant.
7. **Strict zero-cost target:** No required paid service or paid inference API.
8. **Evidence before optimization:** Correctness and reproducibility come before quantization or performance tricks.

## 3. Final product decisions

| Area | Decision |
|---|---|
| Product identity | NEXUS AI Lab |
| Visual direction | Premium, restrained dark AI research lab |
| Theme | Dark and light modes |
| Homepage | Chat-first, ChatGPT-style |
| Playground | Dedicated page, integrated into the website |
| Model loading | Explicit user action; do not preload on homepage |
| Conversation history | Browser-local persistence |
| Model controls | Simple controls by default |
| Mobile | Full responsive website; inference is capability-checked |
| Limitations disclosure | Visible in the chat experience, with full details on Evaluation/Documentation |
| Inference | Browser-side, closed-book for v0.1 |
| Budget | Strict ₹0 |
| External LLMs | Prohibited as answer generators or hidden fallback |
| Backend | No inference backend in v0.1 |

## 4. Target visitor experience

### 4.1 First visit / homepage

When a visitor opens the website:

- Show NEXUS branding and a clean chatbot-style interface immediately.
- Show a short introduction: “An independently built language model.”
- Display the message composer and a small set of example prompts.
- Show an explicit “Load NEXUS” action or equivalent clear first-use action.
- Do not download model files until the visitor explicitly requests loading or submits a prompt that clearly triggers the loading flow.
- Clearly state that NEXUS is experimental and may produce incorrect or repetitive answers.
- Keep links to Research, Benchmarks, Architecture and Documentation discoverable without making the homepage look like a dashboard.

The composer may be visible before model loading, but the UI must not imply that the model is ready. If the visitor submits a prompt before loading, explain that the model must first be loaded and ask for the explicit action.

### 4.2 Main navigation

Recommended navigation:

- **Primary chat (`/`)** and **dedicated `/playground`** — `/` opens directly into the ChatGPT-style homepage; `/playground` shares the same client-side inference engine for prompt inspection and token breakdown.
- **Research** — training process, datasets, experiment timeline and research notes.
- **Benchmarks** — model quality, evaluation results, failure analysis and performance.
- **Architecture** — transformer configuration, tokenizer, inference pipeline and generation.
- **Docs** — model card, usage, privacy, limitations and technical documentation.

GitHub and Hugging Face links should be available in the navigation or footer. Keep the navigation compact.

### 4.3 Chat layout

Desktop:
- Collapsible left sidebar.
- New chat action.
- Recent local conversations.
- Rename and delete conversation actions.
- Main message area.
- Composer anchored at the bottom.
- Model status and simple response-length control.
- Theme control and access to model information.

Mobile:
- Chat remains the primary screen.
- Sidebar becomes a drawer.
- Composer remains usable with the on-screen keyboard.
- Controls must not crowd the conversation.
- Model loading and compatibility messages must be readable.

### 4.4 Chat features

Gen-0 required features:

- New conversation.
- Local conversation history.
- Rename conversation.
- Delete one conversation.
- Clear all conversations.
- Copy response.
- Stop generation.
- Regenerate response.
- Model loading status.
- Error and retry states.
- Response-length selector.
- Dark/light theme.
- Export conversation as a local file, if it can be implemented safely without a backend.

Do not include file uploads, voice, web search, plugins, shareable hosted conversations or external RAG in Gen-0.

## 5. Model identity and release candidate

The current provisional Gen-0 candidate is **Exp-1b**. It is a provisional selection based on the controlled comparison available so far, not a claim that it is universally best or that it has reliable reasoning.

| Property | Current value |
|---|---:|
| Model family | NEXUS |
| Release label | v0.1 (planned) |
| Parameters | 17,465,088 (~17.46M) |
| Vocabulary | 8,000 |
| Context length | 512 tokens |
| Transformer layers | 8 |
| Attention heads | 6 |
| Hidden dimension | 384 |
| Feed-forward dimension | 1,536 |
| Tokenizer SHA-256 | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` |
| Provisional checkpoint | Exp-1b `best_val.pt` |
| Provisional checkpoint SHA-256 | `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872` |

Checkpoint path used during experiments:

`/content/drive/MyDrive/nexus-llm-runs/exp1b_curated_sft_run/checkpoints/best_val.pt`

Before publication, verify the exact checkpoint file, hash, configuration, tokenizer and provenance. Do not assume that a local path or old report proves the current artifact is unchanged.

## 6. Website information architecture

### 6.1 Chat / Home

Purpose: let a visitor try NEXUS immediately.

Sections:
1. Brand and compact navigation.
2. Chat-first welcome state.
3. Explicit model-load action.
4. Suggested prompts.
5. Conversation interface.
6. Visible experimental-model notice.
7. Small links to model overview and research.

### 6.2 Research

Purpose: explain how NEXUS was built.

Include:
- Project motivation and scope.
- From-scratch training methodology.
- Dataset sources and processing.
- Pretraining and supervised fine-tuning stages.
- Experiment timeline: Stage-1, Exp-1a, Exp-1b and Exp-1c v2.
- Experiment configurations and checkpoint provenance.
- Reproducibility information.
- Known methodological limitations.

Do not present every experiment as an improvement. Show trade-offs and negative results.

### 6.3 Benchmarks

Purpose: provide a transparent view of model quality and runtime performance.

Recommended subsections:
- Training curves.
- Validation metrics.
- Language and instruction-following diagnostics.
- Mathematics/reasoning tests.
- Repetition and EOS behavior.
- Experiment comparison.
- Qualitative examples.
- Failure analysis.
- Browser inference performance.

All charts must be generated from actual saved logs or evaluation artifacts. Never fabricate values or use illustrative chart data as if it were measured.

Important comparison rules:
- Compare experiments only when prompts, targets, decoding settings and evaluator are identical.
- Label small diagnostic sets as smoke tests, not broad benchmarks.
- Do not compare validation perplexity across different validation datasets as if directly comparable.
- Show sample counts and evaluation settings beside metrics.
- Preserve negative results and known weaknesses.

### 6.4 Architecture

Explain:
- Transformer model configuration.
- Tokenizer and vocabulary.
- Context window.
- Input formatting used during training.
- Autoregressive next-token generation.
- Browser inference pipeline.
- ONNX runtime and execution providers.
- Artifact integrity verification.

### 6.5 Documentation

Include:
- README.
- Model card.
- Model usage guide.
- Training methodology.
- Dataset and licensing notes.
- Evaluation methodology.
- Limitations and intended use.
- Privacy and security.
- Release notes.
- Gen-1 roadmap.

### 6.6 About

Include project motivation, development approach, repository links and contributor information. Do not invent affiliations, credentials or institutional endorsements.

## 7. Browser inference architecture

Intended pipeline:

1. Visitor explicitly requests model loading.
2. Application checks browser/runtime compatibility (single-threaded SIMD WASM baseline until production-origin headers are verified).
3. Application checks whether cached model, external ONNX weight/data files (if any), tokenizer and configuration artifacts exist.
4. If needed, download the pinned artifacts from an immutable repository revision.
5. Verify SHA-256 of every downloaded and cached artifact (including any external ONNX weight/data files) against digests pinned in trusted application release configuration **before** initializing ONNX Runtime Web.
6. Initialize ONNX Runtime Web and load the verified tokenizer and model configuration.
7. Visitor submits a prompt.
8. Prompt builder formats the current turn using the training-compatible single-turn template (local conversation history is stored for display only and not included in Gen-0 model prompts).
9. Tokenizer produces input token IDs.
10. Budget check ensures current prompt plus reserved output fits within 512 tokens (no silent truncation).
11. ONNX model computes next-token logits.
12. Generation controller applies the validated sampling configuration.
13. Token is decoded incrementally and displayed (with remote Markdown images disabled).
14. Repeat until EOS, maximum output length or user cancellation (cancellation is checked between generation steps and may wait for the current ONNX operation to finish).
15. Dispose tensors and inference resources on success, error and cancellation paths.
16. Save the completed turn to local conversation history (display only).

### Critical compatibility requirements

- Inspect the actual training and Python generation implementation before defining prompt templates.
- Do not introduce ChatML or another chat format unless it matches the model's training format.
- Match tokenizer IDs exactly.
- Match special-token and EOS behavior.
- Match repetition-penalty scope and sampling semantics.
- Compare Python and ONNX outputs with documented numerical tolerances.
- Test generated sequences, not only successful model loading.

### Initial generation candidates

These are candidates to verify, not proven optimal settings:

| Setting | Candidate |
|---|---:|
| Temperature | 0.6 |
| Top-k | 25 |
| Repetition penalty | 1.12 |
| Maximum new tokens | 192 |
| EOS stopping | Enabled |

Simple public response-length choices:
- Short: 64 new tokens.
- Medium: 128 new tokens.
- Long: 192 new tokens.

Do not expose a large advanced-settings panel in the initial release.

### Context management (Gen-0 single-turn default)

The 512-token limit includes all prompt formatting and reserved output tokens.

- **Single-turn inference default:** Local conversation history may be displayed and stored locally in IndexedDB, **but previous messages must not be included in Gen-0 model prompts** until multi-turn behavior is independently tested and approved.
- Count current-turn tokens with the exact NEXUS tokenizer.
- Preserve the current user message; never silently truncate it.
- If the current message exceeds `512 - max_new_tokens`, ask the visitor to shorten the prompt or choose a shorter output length (`64`).
- Do not rely on model-generated summaries for context compression in Gen-0.

### Runtime optimization

Correctness first:
1. Build a simple reference-compatible `fp32` stateless browser inference path.
2. Validate tokenizer parity (exact IDs, decoding, special tokens, Unicode and incremental partial UTF-8) and record actual PyTorch/ONNX numerical differences and greedy-token agreement.
3. Measure real desktop and mobile browser TTFT, tokens/sec and peak memory.
4. Keep KV caching, WebGPU optimization, `fp16`/`int8` quantization and other performance changes behind **separate explicit approval** after measurements.

Do not assume INT8 quality, model size or speed benefits before testing.

## 8. Model loading UX

Use an explicit state machine:

- `NOT_LOADED`
- `CHECKING_DEVICE`
- `DOWNLOADING`
- `VERIFYING`
- `INITIALIZING`
- `READY`
- `ERROR`

Requirements:
- Do not preload on homepage.
- Provide a clear load action.
- Show real progress only when measurable.
- Otherwise show truthful stage-based status.
- Verify checksums before loading.
- Support retry after recoverable failures.
- Prevent multiple concurrent initializations.
- Allow cancellation where technically supported.
- Explain incompatibility and memory failures without silently switching to another model or API.

If a verified model is cached, reuse it where possible.

## 9. Local storage and privacy

Storage:
- IndexedDB: conversations and message records.
- Local storage: theme and UI preferences.
- Cache API or OPFS where supported: model artifacts.

Privacy requirements:
- NEXUS does not transmit prompts or completions to its own servers or third-party inference services.
- No NEXUS inference backend receives prompts.
- No third-party LLM API.
- No prompt analytics or hidden telemetry.
- Provide controls to delete individual conversations and all local history.
- Explain that IndexedDB, OPFS and Cache API storage are subject to browser support, quotas, clearing and eviction, and carry shared-device risks if a browser profile is shared.
- Explain that initial website/model downloads contact hosting providers.
- Do not make absolute claims that browser data can never leave the device: browser extensions, device access, shared devices and browser-level sync are outside NEXUS's control.

## 10. Security requirements

- HTTPS.
- Content Security Policy (draft policy verified live against deployed origins and CDN redirects before release).
- Strict dependency lockfile and dependency audit.
- Safe Markdown rendering and HTML sanitization, with **remote Markdown images explicitly disabled** in model-generated output.
- No unsafe HTML injection, `eval` or arbitrary script execution.
- Validate user input and enforce token/output limits.
- Pin model repository revision and pin expected SHA-256 digests (including every external ONNX weight/data file, tokenizer and config) in trusted application release configuration.
- Verify SHA-256 of both downloaded and cached artifacts before initializing ONNX Runtime Web.
- Do not accept arbitrary user-provided model URLs in v0.1.
- Do not place secrets or tokens in frontend code.
- Keep private training artifacts and credentials out of public assets.
- Prevent concurrent generation from exhausting resources; dispose tensors and inference resources on success, error and cancellation paths.
- Handle download, initialization and inference errors safely.

NEXUS is not a safety-certified assistant. Do not promise that it reliably detects or refuses harmful requests.

## 11. Mobile and browser compatibility

The website must be responsive on mobile and desktop.

Inference availability must be capability-aware:
- Single-threaded SIMD WASM is the initial baseline compatibility target until production-origin COOP, COEP, CORP, CORS and Hugging Face CDN redirect compatibility are verified.
- WebGPU is optional and requires separate testing and approval.
- Detect unsupported runtimes and likely resource constraints.
- Do not force inference on incompatible devices.
- Do not silently fall back to an external AI service.
- Publish tested browser/device information rather than claiming universal compatibility.

## 12. Proposed technology stack

| Layer | Technology |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Styling | Tailwind CSS |
| Components | shadcn/ui |
| Icons | Lucide |
| Motion | Framer Motion, used selectively |
| Charts | Recharts or another lightweight charting library |
| Browser inference | ONNX Runtime Web |
| Baseline execution | WASM |
| Optional execution | WebGPU after validation |
| Local history | IndexedDB |
| Model artifact hosting | Hugging Face Hub |
| Static website hosting | Cloudflare Pages |
| Version control | GitHub |

The final framework and static-export configuration must be verified against the hosting provider's current capabilities before implementation.

## 13. Strict ₹0 deployment architecture

- Static website hosted on Cloudflare Pages Free.
- Public, version-pinned ONNX model artifacts hosted on Hugging Face Hub.
- Browser-side inference.
- No paid API.
- No always-on inference server.
- No paid GPU endpoint.
- No required paid database.
- No hidden fallback LLM.

Free plans have quotas, bandwidth limits and provider policy changes. Do not promise unlimited availability or unlimited downloads. Measure artifact size and test public download behavior.

## 14. Performance measurements to publish

Measure on real devices:
- Initial website load.
- Model download size.
- Model download duration.
- Model initialization time.
- Time to first token.
- Tokens per second.
- Peak browser memory, where measurable.
- Runtime provider (WASM/WebGPU).
- Browser/device used.
- Error rate and cancellation behavior.

Do not publish estimated or simulated numbers as measurements.

## 15. Release acceptance gates

### Gate A — Artifact integrity
- Checkpoint provenance verified.
- Checkpoint SHA-256 verified.
- Tokenizer hash verified.
- Model configuration verified.
- Model artifacts pinned to an immutable revision.

### Gate B — Inference correctness
- Python/tokenizer parity.
- Python/ONNX numerical parity.
- Special-token and EOS parity.
- Generation behavior parity.
- Regression prompts pass documented checks.

### Gate C — Browser prototype
- Real NEXUS response generated in browser.
- WASM compatibility verified on supported desktop browser.
- WebGPU tested separately if implemented.
- Memory and performance measured.
- Failure and cancellation states tested.

### Gate D — Product quality
- Chat-first homepage.
- Responsive navigation.
- Local history and deletion.
- Explicit model loading.
- Visible limitations notice.
- Safe message rendering.
- Research and benchmark pages use verified data.

### Gate E — Release
- Public model revision pinned.
- Public site uses the correct artifact.
- No secrets exposed.
- Zero-cost deployment verified against current provider limits.
- Final release checklist completed.
- Public claims match measured evidence.

## 16. Out of scope for Gen-0

- Retraining or changing model architecture as part of website work.
- External pretrained model integration.
- External LLM API fallback.
- RAG and web search.
- File uploads.
- Voice input/output.
- Plugins or tool use.
- Multi-user cloud accounts.
- Cloud-synchronized chat history.
- Paid inference infrastructure.
- Claims of production-grade general reasoning.

## 17. Project governance and stop gates

- Preserve the existing checkpoint and experiment artifacts.
- Do not overwrite or delete baseline checkpoints.
- Do not modify datasets or training code during deployment work unless separately approved.
- Do not launch training or new model experiments.
- Maintain separate explicit approval gates for: (1) export validation (provisional `Exp-1b` approval covers export validation only), (2) browser application implementation, (3) artifact upload/publication, (4) website deployment and (5) public release.
- Passing technical tests does not automatically authorize the next stage.
- Do not commit or push without explicit approval.
- Do not publish model artifacts or deploy without explicit approval.
- Use separate, reviewable changes.
- Record commands, versions, hashes, test outputs and decisions.
- Stop and report if a required artifact is missing or parity fails.

## 18. Gen-0 release statement

NEXUS Gen-0 is an experimental, independently trained small language model made available as a research demonstration. It may produce incorrect, incomplete, repetitive or incoherent responses. It is not a reliable general-purpose assistant and should not be used as an authority for high-stakes decisions.

The release should demonstrate the real model, its development process, measured behavior and limitations honestly.
