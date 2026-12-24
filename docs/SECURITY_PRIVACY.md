# NEXUS Gen-0 v0.1 — Security & Privacy Specification

**Document status:** Security & privacy design specification (implementation not yet authorized)

**Primary specification:** [NEXUS_GEN0_PRODUCT_SPEC.md](../NEXUS_GEN0_PRODUCT_SPEC.md)

**Threat-model posture:** Static client-side AI web application executing pinned ML artifacts in browser sandbox, zero backend inference, zero user telemetry, strict ₹0 budget.

---

## 1. Privacy Architecture & Data Flows

### 1.1 Client-Side Inference & Local Conversation Storage
- **No transmission to NEXUS or third-party inference services:** NEXUS does **not** transmit prompts or completions to its own servers or any third-party inference services. Tokenization, prompt formatting, ONNX forward passes, sampling, and streaming execute in the visitor's browser Web Worker. *(Do not claim browser data can never leave the device in an absolute sense; browser extensions, OS compromises, shared devices, and browser-level profile sync remain outside NEXUS's control.)*
- **Zero inference backend:** NEXUS Gen-0 has no backend inference API, database, user account system, or analytics endpoint collecting prompt text.
- **No external LLM fallback:** Under no circumstance (load failure, OOM, mobile browser incompatibility, high latency) may the app route prompts to OpenAI, Anthropic, Gemini, Hugging Face Inference API, or any third-party LLM service. Failures terminate visibly in the UI error state.
- **Local persistence & storage risks:**
  - Conversations and messages live in local browser **IndexedDB** (display only — prior turns are not fed into Gen-0 model prompts).
  - UI preferences (`theme`, sidebar toggle) live in **`localStorage`**.
  - Verified model blobs live in **OPFS / Cache API**.
  - IndexedDB, OPFS, and Cache API are subject to **browser support, quotas, manual clearing, and automatic browser eviction**.
  - **Shared-device risk:** Anyone with access to the same OS account or browser profile can read locally stored conversations, preferences, and cached artifacts.
  - UI provides explicit one-click **Delete conversation**, **Clear all conversations**, **Export conversation locally**, and **Clear cached model weights** controls.
  - UI explicitly warns users about storage eviction, clearing, shared-device access, browser extensions, and browser-level profile sync.

### 1.2 Honest Network Privacy Disclosure
- While zero prompts or answers are transmitted, loading the website and downloading model artifacts automatically initiates standard HTTPS requests to **Cloudflare Pages** (static site assets) and **Hugging Face Hub** (public ONNX weights & tokenizer files), which observe standard HTTP metadata (visitor IP address, user agent, request URL/timestamp) per their respective infrastructure privacy policies.
- Model files do not begin downloading until the visitor clicks **Load NEXUS** (or explicitly confirms loading before sending a prompt).

---

## 2. Supply-Chain & Artifact Integrity

### 2.1 Pinned Immutable Revisions
- Every public model asset URL must point to a pinned **40-character Hugging Face Git commit SHA** (never mutable `resolve/main/` in production builds).
- Arbitrary user-supplied model URLs (`?modelUrl=...` query params or text inputs) are **strictly prohibited** in Gen-0 v0.1 to prevent untrusted model/file injection.

### 2.2 Mandatory Cryptographic SHA-256 Verification
- **Trusted trust anchor:** Expected SHA-256 digests for `model.onnx`, **every external ONNX weight/data file** (e.g., `.onnx_data` if generated), `tokenizer.json`, and `model_config.json` **must be pinned in trusted, version-controlled application release configuration** compiled directly into the static website bundle (`web/src/config/releaseArtifacts.ts`). A remote `artifacts_manifest.json` fetched from the same host/CDN as the model weights is informational only and **must never be the sole source of expected hashes**.
- Before passing any model or tokenizer bytes to `InferenceSession.create(...)` (ONNX initialization) or the BPE parser:
  1. Compute SHA-256 via WebCrypto (`crypto.subtle.digest("SHA-256", buffer)` — or incremental WASM/JS SHA-256 if streaming chunks exceed comfortable single-buffer copies) on **both** newly downloaded artifacts and cached OPFS/Cache API reads.
  2. Compare lowercase hex digest in exact equality against the trusted app-pinned release configuration.
  3. On mismatch: **abort loading**, delete the corrupted/tampered cached entry immediately, never initialize ONNX Runtime Web, and display an explicit `Checksum Verification Failed` error.
- **Baseline Provenance Anchors:**
  - Tokenizer SHA-256: `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`
  - Provisional `Exp-1b` PyTorch checkpoint SHA-256: `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872`
  - Derived ONNX artifact SHA-256(s): recorded during Phase 1 export and pinned into trusted app release config before release.

---

## 3. Content Security Policy (CSP) & Browser Hardening (Draft — Verify Before Release)

Candidate HTTP security headers for Cloudflare Pages (`web/public/_headers`) — **all origins and directives below are draft baselines to verify against live builds and network traces, not assumed compatible**:

```text
/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: no-referrer
  Permissions-Policy: camera=(), microphone=(), geolocation=(), interest-cohort=()
  Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self' <VERIFIED_HF_ORIGINS_AND_CDN_REDIRECTS>; worker-src 'self' blob:; object-src 'none'; base-uri 'self'; form-action 'none'; frame-ancestors 'none';
```

### Verification Tasks Required Before Release (Phases 0, 3 & 5)
1. **Hugging Face redirect origins & `connect-src`:** Do not assume static wildcard domains cover every redirect hop. Capture exact live redirect chain (`resolve/<sha>/` -> CDN origin(s)), CORS headers, and `Content-Length` visibility in DevTools and narrow `connect-src` to exact verified origins.
2. **COOP / COEP / CORP compatibility:** Do **not** assume `Cross-Origin-Opener-Policy: same-origin` / `Cross-Origin-Embedder-Policy: require-corp` works with Hugging Face downloads (or third-party resources). Test live `Cross-Origin-Resource-Policy` headers before enabling `SharedArrayBuffer` multi-threading; otherwise keep single-threaded WASM as the verification target.
3. **`'wasm-unsafe-eval'` vs `'unsafe-eval'`:** Verify whether the pinned `onnxruntime-web` build initializes cleanly under `'wasm-unsafe-eval'` across Chrome, Firefox, and Safari. Keep `'unsafe-eval'` banned.
4. **`script-src` & Next.js static export:** Test whether Next.js `output: 'export'` emits inline bootstrap/hydration scripts; resolve with strict hashes if needed rather than broadening `script-src` to `'unsafe-inline'`.
5. **`style-src` & `worker-src`:** Verify Tailwind CSS, Recharts, shadcn/ui, and the bundled Web Worker + ORT WASM loader produce zero CSP violations in production `out/` preview.
6. **No `eval`, `new Function`, or `innerHTML`:** Static lint rule + grep check in CI before release.

---

## 4. Safe Output Rendering & XSS Prevention

Because NEXUS outputs unconstrained user-prompted token continuations (and could echo malicious payloads typed by the user or retrieved in future stages):
1. **Strict Markdown Sanitization:** Render assistant output with `react-markdown` + `remark-gfm` **without** `rehype-raw` so raw HTML tags (`<script>`, `<img onerror=...>`, `<iframe>`) are rendered as inert escaped text, never parsed into DOM nodes.
2. **URL Allowlist & Disabled Remote Images:** Override link renderer (`components={{ a }}`) so only `https:` and `http:` schemes are clickable (`rel="noopener noreferrer"`), explicitly blocking `javascript:`, `data:`, and `vbscript:` URIs. **Explicitly disable remote Markdown images** (`components={{ img: ... }}` rendering inert alt text or plain text URL instead of `<img>` tags) so model-generated output cannot trigger external image requests or tracking pixels.
3. **User Input Escaping:** User messages render purely as plain text (`whitespace-pre-wrap`), never Markdown/HTML.
4. **Local Export Sanitization:** Conversation exports (JSON / `.md` file download) use Blob URLs created client-side with sanitized filenames and MIME types (`application/json` / `text/markdown`).

---

## 5. Input, Resource & Denial-of-Service Guards

1. **Prompt Length Enforcement:** Hard UI + inference-worker validation enforces single-turn `promptTokens <= 512 - maxNewTokens` (prior chat turns are NOT included in Gen-0 prompts; hard reject/warn before calling ORT; never pass truncated `> 512` inputs to `position_embedding`). Maximum character cap (e.g., `4,000` chars) prevents browser tokenizer freezes on huge paste bombs.
2. **Output Bound:** Fixed `max_new_tokens` selector (`64` / `128` / `192`), hard-capped at `192` in Gen-0 worker code.
3. **Single-Flight Concurrency Mutex:** Inference Worker drops or rejects overlapping `generate` or `loadModel` commands while active, preventing runaway WebAssembly heap exhaustion.
4. **User Cancellation & Resource Disposal:** Active `AbortController` flag is **checked between autoregressive generation steps and may wait for the current ONNX operation to finish**. Properly dispose all ORT tensors and inference resources in `finally` blocks across **success, error, and cancellation** paths.

---

## 6. Dependency, Secret & Artifact Hygiene

- **No secrets in frontend:** Zero `.env` tokens, zero `HF_TOKEN`, zero API keys bundled in `web/`. Automated CI/pre-release scan checks `web/src/` and compiled `web/out/` for token patterns (`hf_`, `github_pat_`, `sk-`, `AIza`, `.pt` paths).
- **Private / non-public artifacts excluded:** Training shards, `.pt` checkpoints (`211.8 MB`), internal Colab drive mounts, and raw dataset dumps stay outside Git and outside static `web/public/`.
- **Supply-chain lockfile & audits:** Commit lockfile (`package-lock.json` or `pnpm-lock.yaml`), pin exact `onnxruntime-web` version, run `npm audit --omit=dev` (blocking unresolved high/critical runtime vulnerabilities before release).
- **HTTPS only:** Enforced by Cloudflare Pages (`https://` automatic redirect).

---

## 7. Known Privacy, Safety & Alignment Limitations

1. **No Safety Filtering / Refusal Guarantee:** `NEXUS` Gen-0 (`17.46M` params, `Exp-1b`) is an experimental base/SFT language model without safety RLHF or content-moderation classifiers. It may emit nonsensical, biased, factually false, or unsafe text if prompted adversarially; website disclaimers state this explicitly.
2. **Browser Sandbox Caveats:** Browser extensions, compromised OS environments, or third-party browser cloud profile sync (`IndexedDB` / `localStorage` sync if enabled by user browser) are outside application control.
3. **No Server Verification of Client Integrity:** As a static site, enforcement occurs within the visitor's trusted browser runtime.
