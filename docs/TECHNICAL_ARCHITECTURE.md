# NEXUS Gen-0 v0.1 — Technical Architecture

**Document status:** Technical design specification (implementation not yet authorized)

**Primary specification:** [NEXUS_GEN0_PRODUCT_SPEC.md](../NEXUS_GEN0_PRODUCT_SPEC.md)

**Model candidate (provisional):** `nexus-20m` (`Exp-1b`, `17,465,088` parameters)

**Budget & Runtime Model:** Strict ₹0 static hosting (`Cloudflare Pages Free`) + public model artifacts (`Hugging Face Hub`) + client-side inference and local conversation storage (`ONNX Runtime Web`).

---

## 1. High-Level System Architecture

```text
+-------------------------------------------------------------------------+
| VISITOR BROWSER (Client-side inference and local conversation storage)   |
|                                                                         |
|  +---------------------------+      +--------------------------------+  |
|  | Next.js Static App (UI)   |      | Browser Storage                |  |
|  | - Chat Workspace (/)      | <--> | - IndexedDB (Chats & Messages) |  |
|  | - Playground (/playground)|      | - Cache API / OPFS (ONNX+Tok)  |  |
|  | - Research / Benchmarks   |      | - localStorage (Theme/UI prefs)|  |
|  | - Architecture / Docs     |      +--------------------------------+  |
|  +------------+--------------+                                          |
|               | postMessage (structured commands & streamed tokens)     |
|               v                                                         |
|  +-------------------------------------------------------------------+  |
|  | Dedicated Inference Web Worker (singleton shared by / & /playground)| |
|  | 1. Check compatibility (WASM / SIMD / optional WebGPU / mem hint) |  |
|  | 2. Fetch pinned artifacts (if cache miss) + AbortController       |  |
|  | 3. WebCrypto SHA-256 check vs TRUSTED app-pinned release config   |  |
|  | 4. Exact ByteLevel BPE Tokenizer (golden-vector parity verified)  |  |
|  | 5. Prompt Builder (single-turn default, 512-tok budget guard)     |  |
|  | 6. ONNX Runtime Web Session (WASM baseline; WebGPU gated)         |  |
|  | 7. Autoregressive Loop (temp, top-k, rep_penalty=generated, EOS)  |  |
|  +------------+------------------------------------------------------+  |
+---------------|---------------------------------------------------------+
                | HTTPS GET (read-only static assets; ZERO prompts sent)
    +-----------+-----------------------------------+
    |                                               |
    v                                               v
+-------------------------------+     +-----------------------------------+
| Cloudflare Pages Free         |     | Hugging Face Hub (Public Repo)    |
| - Static Next.js export (out/)|     | - Pinned immutable commit SHA     |
| - Draft CSP / hdrs (verify)   |     | - model.onnx (+ external data?)   |
| - Verified JSON metrics data  |     | - tokenizer.json + model_config   |
| - Trusted pinned SHA-256 cfg  |     | - artifacts_manifest.json (info)  |
+-------------------------------+     +-----------------------------------+
```

---

## 2. Frontend Stack & Static Export Architecture

| Layer | Choice | Notes & Verification Requirement |
| :--- | :--- | :--- |
| Framework | Next.js (App Router, `output: 'export'`) + React + TypeScript | Must generate pure static files (`out/`) for Cloudflare Pages Free; `images: { unoptimized: true }`; zero Server Actions, API routes, or SSR middleware. |
| Styling & UI | Tailwind CSS + shadcn/ui + Lucide Icons | Dark/light CSS variables; accessible primitives (`Dialog`, `Drawer`, `Tooltip`). |
| Motion | Framer Motion | Minimal/selective transitions respecting `prefers-reduced-motion`. |
| Charts | Recharts | Charts read exclusively from static verified JSON files exported from `experiments/logs/` and `EXP0_*`/`EXP1*` reports — zero synthetic series. |
| Markdown | `react-markdown` + `remark-gfm` (no `rehype-raw`) | Strict XSS-safe rendering; no raw HTML pass-through; **remote Markdown images explicitly disabled** (prevents model-generated external image requests). |

### Proposed Repository Integration Structure
```text
d:\NEXUS-LLM\
  nexus/
    export/
      export_onnx.py           # Planned Phase 1: PyTorch -> ONNX exporter + metadata embed
      validate_export.py       # Planned Phase 1: Logit & greedy sequence parity checks
  scripts/
    export_web_artifacts.py    # Planned Phase 1/4: Generates pinned manifest + verified chart JSONs
  tests/
    test_export_parity.py      # Planned Phase 1: Tokenizer + PyTorch/ONNX numerical parity
  web/                         # Planned Phase 2-3: Next.js static export application
    package.json               # Pinned dependencies + lockfile
    next.config.ts             # output: 'export', trailingSlash / static asset config
    public/_headers            # Cloudflare Pages CSP, X-Content-Type-Options, Referrer-Policy
    src/
      app/                     # Routes: /, /playground, /research, /benchmarks, /architecture, /docs, /about
      components/              # chat/, playground/, layout/, charts/, docs/
      config/
        releaseArtifacts.ts    # TRUSTED app-pinned HF commit SHA + expected SHA-256 digests
      inference/
        tokenizer.ts           # ByteLevel BPE (custom or third-party) passing 100% golden parity
        prompt.ts              # formatSftPrompt (single-turn default) + 512-tok budget guard
        sampler.ts             # temp, top_k, generated-span repetition_penalty, EOS=3
        loader.ts              # 7-state FSM + Cache API/OPFS + WebCrypto SHA-256 vs releaseArtifacts.ts
        worker.ts              # Singleton Web Worker shared across / and /playground
      storage/
        chatDb.ts              # IndexedDB conversation/message persistence + export
      data/verified/           # Versioned JSON exports of actual training/eval logs
```

---

## 3. Model & Python-to-ONNX Export Architecture

### 3.1 Verified Source Model (`nexus-20m`, Provisional Candidate: `Exp-1b`)
Inspected directly in [nexus/model/transformer.py](../nexus/model/transformer.py), [nexus/model/attention.py](../nexus/model/attention.py), [nexus/model/embeddings.py](../nexus/model/embeddings.py), and [configs/model_nexus_20m.yaml](../configs/model_nexus_20m.yaml):
- `vocab_size = 8000`, `context_length = 512`, `n_layers = 8`, `n_heads = 6`, `d_model = 384`, `d_ff = 1536`, `weight_tying = True`, `bias = True`, `activation = "gelu"`, `norm_type = "layernorm"`, `positional_encoding = "learned"`.
- Measured unique parameter count: **`17,465,088`**.
- **Ops inventory (ONNX friendliness):** Uses explicit `nn.Embedding`, `torch.arange(seq_len)`, `nn.LayerNorm`, `nn.Linear`, `nn.GELU`, `torch.matmul`, static lower-triangular `bool` buffer `causal_mask` slice `[:, :, :seq_len, :seq_len]`, `masked_fill(~causal, -inf)`, and `F.softmax`. No fused Flash/SDPA kernels, no custom CUDA ops, no data-dependent control flow.

### 3.2 Baseline Export Strategy (No KV Cache First -> Measured Optimization Later)
Per Section 7 of [NEXUS_GEN0_PRODUCT_SPEC.md](../NEXUS_GEN0_PRODUCT_SPEC.md) and [08_WEBSITE_AND_DEPLOYMENT.txt](../08_WEBSITE_AND_DEPLOYMENT.txt):
1. **Canonical Gen-0 Runtime (`fp32` KV-Cache Unified Graph — promoted in Phase 2C):**
   - `model_kv_fp32_exp.onnx` (`82,209,937` B / `78.40 MiB`, SHA-256 `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90`).
   - **Inputs:** `input_ids` (`int64 [B, T_new]`), `position_ids` (`int64 [B, T_new]`), and `16` flat `past_key/value_0..7` (`float32 [B, 6, T_past, 64]`; `T_past=0` on prefill).
   - **Outputs:** `logits` (`float32 [B, T_new, 8000]`) + `16` `present_key/value_0..7` (`[B, 6, T_past + T_new, 64]`).
   - **Isolation:** Fresh empty KV tensors per independent request, never shared across sessions/turns; all tensors disposed on swap and `finally` across success/error/cancel.
2. **Preserved Reference / Fallback (`fp32` stateless `(B=1, T)`):**
   - `model_fp32.onnx` (`82,515,843` B / `78.69 MiB`, SHA-256 `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6`), selectable via `engineMode: "stateless"` inside the same canonical worker [worker.ts](../web/src/inference/worker.ts).
   - **Parity recorded (Phase 1 / 2B / 2C):** `max_abs_diff <= 4.01e-5` vs PyTorch (`0.0` prefill diff vs stateless ONNX), `8/8` exact greedy-token agreement in Python ORT and Chrome `159` WASM.
3. **Post-Baseline Optimizations (Separate Explicit Approval Required):**
   - Do **not** start **weight-tie deduplication**, **FP16/INT8 quantization**, or **WebGPU optimization** without separate explicit user approval.
   - Theoretical weight floors remain `~69.86 MB` (`fp32`), `~34.93 MB` (`fp16`), and `~17.5–22 MB` (`int8` est.); quantization (`weight_tying` between `token_embedding` and `lm_head`) must never be assumed lossless.

### 3.3 Performance Risk: Stateless Autoregressive Inference
A stateless (`no KV cache`) ONNX graph recomputes the entire prefix on every generated token:
- **Quadratic attention & redundant compute:** Generating `N` new tokens from a prompt of length `P` runs `N` full forward passes over sequence lengths `P, P+1, ..., P+N-1`. Self-attention cost scales as `O(N * (P + N/2)^2)` and MLP/embedding/LayerNorm work scales as `O(N * (P + N/2))`. Near the `512`-token ceiling with `max_new_tokens=192`, `192` full passes recompute tens of thousands of token positions per answer.
- **Logit transfer overhead:** Returning full `[1, seq_len, 8000]` `float32` logits copies up to `512 * 8000 * 4 B` (~`16.4 MB`) per step across WASM/JS boundaries unless sliced to last-token logits `logits[:, -1, :]` in the exported graph.
- **Memory & device thermal risk:** Theoretical weight floors (`~69.86 MB` `fp32`, `~34.93 MB` `fp16`, `~17.5–22 MB` `int8` est.) exclude ORT WASM runtime binary, heap overhead, and intermediate activations. Sustained stateless loops may cause noticeable desktop latency or OOM/thermal throttling on mobile browsers.
- **Measurement-before-optimization rule:** Measure real desktop and mobile browser TTFT, per-step latency vs sequence length, tokens/sec, and peak memory first (Phases 2 and 5). Keep KV caching, `logits[:, -1, :]` slicing, WebGPU, and `fp16`/`int8` quantization behind **separate explicit approval** after measurements.

---

## 4. Tokenizer Architecture & Parity Requirements

Inspected directly in cached Drive `tokenizer.json` (`539,594` bytes, SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`) and [tokenizer/train_tokenizer.py](../tokenizer/train_tokenizer.py):
- **Type:** `BPE` (`unk_token="<|unk|>"`, `byte_fallback=false`, `fuse_unk=false`, `ignore_merges=false`).
- **Special tokens:** `0: "<|pad|>"`, `1: "<|unk|>"`, `2: "<|bos|>"`, `3: "<|eos|>"`.
- **Normalizer / Post-processor:** `null` / `null`.
- **Pre-tokenizer:** `ByteLevel` (`add_prefix_space=false`, `trim_offsets=true`, `use_regex=true`).
- **Decoder:** `ByteLevel` (`add_prefix_space=true` metadata, `trim_offsets=true`, `use_regex=true`).

### Browser Tokenizer Options (Complexity & Parity Gate)
1. **Option 1 (Custom TypeScript `ByteLevel` BPE implementing `tokenizer.json` directly):** Avoids large third-party tokenizer WASM bundles, **but carries non-trivial correctness and maintenance risk**: exact GPT-2 pre-tokenization regex behavior (`use_regex=true`, `add_prefix_space=false`, Unicode `\p{L}`/`\p{N}` classes, contractions, whitespace/newline splitting), byte-to-Unicode bijection, BPE merge-rank tie-breaking, special-token handling, and incremental streaming UTF-8 decoding (partial multi-byte sequences) are easy to subtly get wrong. Do not assume a minimal/trivial LOC implementation is sufficient.
2. **Option 2 (Third-party JS/WASM HuggingFace tokenizer, e.g., `@huggingface/tokenizers` / `@huggingface/transformers` subset):** Leverages mature Rust/JS parity logic, at the cost of extra dependency/bundle size and CSP/WASM verification.
- **Hard Parity Requirement (applies equally to custom and third-party choices):** Neither option may be accepted until it passes **100% exact golden-vector encode and decode parity against `tokenizers==0.22.2`** across English STEM text, multi-digit/decimal numbers (`12`, `18`, `60`, `2.5`, `150`, `12345`), punctuation, contractions, newlines (`\n`, `\n\n`), whitespace-only and empty inputs, prompt boundaries (`"Question: ...\nAnswer:"` + `" "`), multi-byte UTF-8 (`π`, `²`, `→`, emoji, partial streaming byte sequences), and special tokens (`<|pad|>`, `<|unk|>`, `<|bos|>`, `<|eos|>`).

---

## 5. Prompt Formatting, Context Window & Generation Pipeline

### 5.1 Training-Compatible Prompt Contract (`nexus/data/sft.py`)
Inspected in [nexus/data/sft.py:109-115, 1339-1340](../nexus/data/sft.py#L109-L115) and [run_diagnostic_benchmark.py:631-653](../STAGE6A_ACCURACY_AUDIT/benchmark/run_diagnostic_benchmark.py#L631-L653):
- **Single-turn closed-book format (`Exp-1b`):**
  ```text
  Question: <trimmed_user_question>\nAnswer:
  ```
  - **No `<|bos|>` prepended.**
  - **No trailing space after `Answer:`** in `prompt_ids` — the model learned to emit the leading space `" "` as its first response token (preserving `ByteLevel(add_prefix_space=false)` seam invariance).
  - **EOS token:** `<|eos|>` (`id = 3`). Strip `skip_special_tokens` on display and halt immediately when `token_id === 3`.

### 5.2 Single-Turn Default & Deferred Multi-Turn Context Policy
- `Exp-1b` (`11,329` training rows) was trained strictly on **single-turn Q&A** (`0` multi-turn dialogs, `0` `Context:` rows). Concatenating earlier turns into `Question: q1\nAnswer: a1\nQuestion: q2\nAnswer:` is **untrained out-of-distribution input** for `Exp-1b`.
- **Gen-0 v0.1 Default Policy (Mandatory):**
  1. **Single-turn inference only:** IndexedDB stores and displays full local conversation history for the visitor, **but `prompt.ts` MUST NOT include previous turns in the model prompt**. Every submission sends strictly `Question: <current_trimmed_user_message>\nAnswer:`.
  2. **Exact current-turn token budget:** Compute exact token count via the parity-verified NEXUS tokenizer (`prompt_budget = 512 - selected_max_new_tokens`, e.g., `512 - 128 = 384` tokens).
  3. **No silent truncation:** If the current user message alone exceeds `prompt_budget`, disable Send and instruct the visitor to shorten the question or choose a shorter output length (`64`).
  4. **Deferred multi-turn gate:** Including prior turns in the prompt is **out of scope for Gen-0 v0.1** until multi-turn prompt behavior is independently tested, evaluated for regressions/loops, and explicitly approved.

### 5.3 Generation Controller Semantics (`nexus/evaluation/generate.py`)
Must match [nexus/evaluation/generate.py:9-117](../nexus/evaluation/generate.py#L9-L117) identically:
1. Encode prompt IDs (`<= 512 - max_new_tokens`).
2. Loop `step = 0 .. max_new_tokens - 1`:
   - Slice `idx_cond = idx[:, -512:]` (prevent `position_embedding` out-of-bounds).
   - Run ONNX session -> extract last-step logits `logits[0, -1, :]`.
   - Apply **repetition penalty** (`1.12` default candidate) with **`penalty_scope = "generated"`** ONLY on `unique(generated_ids)`:
     - `v > 0 ? v / penalty : v * penalty`.
   - Decode selection:
     - If `temperature <= 0`: `argmax`.
     - Else: divide logits by `temperature` (`0.6` candidate), keep top `k` (`25` candidate) setting others to `-Infinity`, `softmax`, multinomial sample (`PRNG` deterministic if seed provided for tests).
   - Emit token (UTF-8 incremental `ByteLevel` decode), append to `generated_ids`, stop on `token_id === 3` (`<|eos|>`) or user `AbortSignal`.
   - **Cancellation & disposal contract:** `AbortSignal` is checked **between generation steps** and may wait for the current ONNX operation to finish. Always dispose intermediate input/output ORT tensors and inference resources in `try/finally` blocks across **success, error, and cancellation** paths.
- **Note on Candidate Sampling (`T=0.6, top_k=25, rep=1.12`):** `Exp-1b` benchmark artifacts were run at `T=0.0` (`rep=1.0` and `1.12`). Phase 1 must test `(T=0.6, top_k=25, rep=1.12)` vs `(T=0.0, rep=1.12)` in Python before shipping default Gen-0 web generation parameters.

---

## 6. ONNX Runtime Web, WASM/WebGPU & Model Loading FSM

### 6.1 Execution Providers
- **Initial Baseline (`wasm`, single-threaded SIMD):** Run `onnxruntime-web` with `numThreads = 1` inside a dedicated **Web Worker** (keeping UI responsive) as the **initial baseline until production-origin compatibility is verified**.
- **Production-Origin Header & Redirect Verification (`COOP`/`COEP`/`CORP`/`CORS`):** `ort.env.wasm.numThreads > 1` requires `SharedArrayBuffer` (`Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: require-corp`). **Do not assume** live Hugging Face CDN redirects return `Cross-Origin-Resource-Policy: cross-origin` or compatible CORS headers. Production-origin tests must verify `COOP`, `COEP`, `CORP`, `CORS`, `Content-Length`, and full Hugging Face CDN redirect behavior before enabling multi-threading.
- **Optional WebGPU (Separate Approval):** Probed via `navigator.gpu?.requestAdapter()`. Requires separate explicit approval and browser parity/equivalence testing after WASM measurements before enabling.

### 6.2 Loading State Machine & Caching
```text
[NOT_LOADED] --(Click Load)--> [CHECKING_DEVICE] --(Unsupported/Abort)--> [ERROR]
                                       |
                        (Cache Hit in OPFS / Cache API?)
                          /                         \
                       No/Miss                     Yes
                        /                             \
                       v                               |
                 [DOWNLOADING]                         |
                 (HF Pinned Rev +                      |
                  AbortController)                     |
                        \                             /
                         v                           v
                          [VERIFYING (WebCrypto SHA-256)]
                                       |
                        (Match? No -> Evict & [ERROR]; Yes -> Cache write)
                                       v
                                [INITIALIZING (ORT Worker)]
                                  /                  \
                               (Fail)               (OK)
                                 v                   v
                              [ERROR]             [READY]
```

- **Storage Mapping & Browser Limits:**
  - **Model, External Weight/Data & Tokenizer Artifacts:** Browser **OPFS** (Origin Private File System) preferred for large binary blobs with **Cache API** fallback; keyed by `<model_id>@<pinned_revision_sha>`. **Cached artifacts must still pass SHA-256 verification against trusted app-pinned digests before initializing ONNX Runtime Web.** Evict corrupted/mismatched entries immediately.
  - **Conversations & Messages:** **IndexedDB** (`conversations` store + `messages` store indexed by `conversationId, createdAt`), stored locally for **display only** (zero messages sent to NEXUS servers or third-party inference services).
  - **UI Preferences:** `localStorage` (`theme`, `sidebarCollapsed`, `preferredLength`).
  - **Quota / Eviction Caveat:** IndexedDB, OPFS, and Cache API storage are all subject to **browser support, per-origin storage quotas, manual clearing, and automatic browser eviction** (and shared-device profile access).
- **Concurrency Lock:** A single module-level promise/state lock prevents parallel downloads, double ORT session initializations, or simultaneous prompt generations.

---

## 7. Artifact Hosting & CDN Strategy

- **Static Website:** `Cloudflare Pages Free` (`out/` directory from Next.js static export). Verify current provider limits and Next.js static-export compatibility during Phase 0 (current documented `25 MiB` per-file ceiling accommodates HTML/JS/CSS, verified metrics JSON, and `~540 KB` `tokenizer.json`; exact `onnxruntime-web` `.wasm` sizes must be measured before bundling).
- **Model Weights:** Public `Hugging Face Hub` model repository (`https://huggingface.co/<org>/<repo>/resolve/<40-char-commit-sha>/...`), never mutable `main` branch URLs in production releases. **Production-origin tests** must verify exact `COOP`, `COEP`, `CORP`, `CORS`, `Content-Length` exposure, and full Hugging Face CDN redirect behavior.
- **Trusted Release Pinning vs. Remote Manifest:** Expected SHA-256 digests for `model.onnx`, **every external ONNX weight/data file** (e.g., `.onnx_data` if split), `tokenizer.json`, and `model_config.json` **must be pinned inside trusted, version-controlled application release configuration** (`web/src/config/releaseArtifacts.ts`) compiled into the static app bundle and checked on **both newly downloaded and cached copies before** `InferenceSession.create(...)`. A remote `artifacts_manifest.json` hosted alongside the weights is informational/cross-check metadata only and **must never act as the sole trust anchor**.
- **Dataset Licensing Caveat:** Any dataset license notes published in `/docs` or HF model cards remain **pending verification** against exact dataset versions, snapshots, and original upstream licenses before public release.
