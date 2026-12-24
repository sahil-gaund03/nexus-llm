# NEXUS Gen-0 v0.1 — UI & UX Design Specification

**Document status:** Approved for documentation review only (implementation not yet authorized)

**Target release:** NEXUS Gen-0 v0.1

**Primary specification:** [NEXUS_GEN0_PRODUCT_SPEC.md](../NEXUS_GEN0_PRODUCT_SPEC.md)

**Design aesthetic:** Premium, restrained dark-first AI research lab (`dark` default, user-toggleable `light` theme)

---

## 1. Design Philosophy & First-Screen Priority

1. **ChatGPT-style chat-first homepage (`/`):** Opening the site lands directly on a clean conversational workspace — never a marketing hero wall or dense metrics dashboard.
2. **Research-lab credibility without noise:** Secondary links (`Research`, `Benchmarks`, `Architecture`, `Docs`, `About`) live cleanly in a compact top/sidebar header and subtle footer disclosure without competing with the chat canvas.
3. **Radical honesty:** Visible experimental status badges and disclaimers state clearly that NEXUS (`17,465,088` params, `Exp-1b` provisional candidate) runs client-side inference in the browser, uses zero external LLM APIs, and may generate incorrect, incomplete, or repetitive answers. Limited diagnostic observations do not establish reliable subject-matter competence.
4. **No silent model downloads:** Model weights (`~35–70 MB` unquantized, exact ONNX size TBD) never preload on page open. The visitor triggers download explicitly.

---

## 2. Website Sitemap & Navigation Architecture

```text
/                       -> Chat-First Homepage (ChatGPT-style conversational workspace)
/playground             -> Dedicated Interactive Playground (prompt inspection, token breakdown, controlled single-turn test bench)
/research               -> Training Methodology, Datasets, Timeline (Stage-1, Exp-1a, Exp-1b, Exp-1c v2), Limitations
/benchmarks             -> Verified Training Curves, Eval Metrics, Stage6A v2, GSM8K, Failures, Browser Perf
/architecture           -> 8L/6H/384D Transformer, 8k BPE Tokenizer, Prompt Format, Browser ONNX Pipeline
/docs                   -> Model Card, Usage Guide, Dataset/Licensing Notes (pending verification), Eval Methodology, Privacy/Security, Gen-1 Roadmap
/about                  -> Project Motivation, Methodology, GitHub / Hugging Face Links (no fabricated affiliations)
```

> **Separation of `/` and `/playground`:** `/` opens directly into the uncluttered ChatGPT-style chatbot experience. `/playground` is a separate dedicated route sharing the exact same singleton local Web Worker inference engine (zero duplicate model downloads), exposing single-turn prompt inspection (`Question: <q>\nAnswer:`), exact token count/ID breakdown, response-length control, and generation timing readouts without cluttering `/`.

### Compact Top Navigation & Footer Links
- **Desktop top bar (height `52px`):** Sidebar toggle icon + `NEXUS` wordmark + `"Experimental · 17.46M"` badge | Compact text links: `Chat`, `Playground`, `Research`, `Benchmarks`, `Architecture`, `Docs` | Right controls: Model Status Pill (`Not Loaded` / progress / `Ready`), Theme Toggle (`Dark` / `Light`), Info popover (`Model & Limitations`).
- **Footer / Drawer bottom:** Compact links to `About`, `Privacy`, `GitHub`, and pinned `Hugging Face` artifact repo.

---

## 3. Desktop & Mobile Chat Layouts

### 3.1 Desktop Layout (`>= 1024px`)

```text
+------------------------------------------------------------------------------+
| [=] NEXUS [Exp 17.46M]  Chat  Playground  Research  Benchmarks  Arch  Docs  [Status][Theme][i] |
+--------------------+---------------------------------------------------------+
| LEFT SIDEBAR       | MAIN CHAT CANVAS                                        |
| (260px, collapsible|                                                         |
|  to 0px)           |  [Notice Banner: Experimental client-side 17.46M SLM.   |
|                    |   Single-turn v0.1; may be incorrect or repetitive.]    |
| [+ New Chat]       |                                                         |
|                    |   Empty State OR Scrollable Message Thread              |
| Recent Local Chats |   - User bubbles (right-aligned, plain wrapped text)    |
|  - Photosynthesis  |   - Assistant turns (left-aligned, safe Markdown,       |
|    [Rename][Del]   |     no remote images, stop badge, Copy / Regenerate)    |
|  - Binary search   |                                                         |
|  - Math test       |                                                         |
|                    |                                                         |
| ------------------ | ------------------------------------------------------- |
| [Export JSON/MD]   |  [ Model Loading Card / Ready Pill ]                    |
| [Clear All Chats]  |  +---------------------------------------------------+  |
|                    |  | Ask NEXUS anything... (Enter to send, Shift+Enter)|  |
| Local IndexedDB    |  | [Length: Short 64 | Medium 128 | Long 192] [Send] |  |
| (display only;     |  +---------------------------------------------------+  |
|  shared-device risk|  Single-turn prompt · 0 / (512 - maxNew) tok · WASM     |
| About | Privacy    |                                                         |
+--------------------+---------------------------------------------------------+
```

- **Collapsible sidebar (`260px`):** Open by default on desktop `>= 1024px`, collapses cleanly via header toggle `[=]` or keyboard shortcut (`Ctrl/Cmd + B`), state persisted in `localStorage`.
- **Conversation list items:** Title truncated cleanly (`1` line) with inline hover/focus menu for `Rename` (inline input) and `Delete` (confirmation for active/destructive clear).

### 3.2 Mobile Layout (`< 768px` and Tablet `768px–1023px`)

```text
+--------------------------------------+
| [=] NEXUS       [Status Pill] [Theme]|
+--------------------------------------+
| [Compact experimental notice - 1 ln] |
|                                      |
|   Chat Thread / Empty Welcome Card   |
|   (full viewport width, 16px pad)    |
|                                      |
|   [Capability Warning / Load Card]   |
|                                      |
+--------------------------------------+
| [Textarea: Ask NEXUS...            ] |
| [Med (128) v]        [Load / Send ^] |
+--------------------------------------+
```

- **Navigation Drawer:** Sidebar and top research links collapse into a left slide-over drawer (`max-width: 300px`) opened via `[=]`, containing `New Chat`, local conversations (`Rename`/`Delete`), page navigation (`Chat`, `Playground`, `Research`, `Benchmarks`, `Architecture`, `Docs`, `About`), theme toggle, and `Clear All`.
- **Virtual Keyboard Safety:** Layout uses `100dvh` (dynamic viewport height) so the anchored composer stays visible above iOS/Android software keyboards without horizontal overflow.
- **Uncluttered Controls:** Model status is condensed into a single tappable status pill (`Not Loaded`, `42%`, `Ready`, `Error`); response-length selector uses a compact 3-choice segmented chip or select (`64` / `128` / `192`).

---

## 4. Component-Level UI Breakdown

| Component | Responsibility | Key Props / State |
| :--- | :--- | :--- |
| `AppShell` | Responsive header, sidebar/drawer state, theme provider, route outlet | `theme`, `sidebarOpen`, `mobileDrawerOpen` |
| `ConversationSidebar` | List local IndexedDB threads, `+ New Chat`, inline `Rename`, `Delete`, `Clear All`, local `Export` | `conversations[]`, `activeId`, CRUD callbacks |
| `ModelStatusBanner` | Reflects explicit 7-state loading FSM (`NOT_LOADED` through `READY`/`ERROR`) + compatibility notice | `loadState`, `progressBytes`, `totalBytes`, `backend`, `errorDetail` |
| `ChatWelcomeEmptyState` | Shows `"An independently built language model"`, `Load NEXUS` primary CTA, experimental notice, 4 suggested STEM/CS prompts | `loadState`, `onLoadModel()`, `onSelectPrompt(text)` |
| `MessageList` | Renders locally saved user + assistant messages (**display only**; prior turns never sent to Gen-0 prompts), streaming token cursor, metadata footer (`tokens`, `tok/s`, `stopReason`), single-turn notice | `messages[]`, `isGenerating`, `promptTokensUsed` |
| `AssistantMessageCard` | Safe Markdown rendering (XSS-sanitized, **remote Markdown images explicitly disabled**), `Copy`, `Regenerate` (last turn only), `Stop` button while active, `"Client-side output by experimental NEXUS"` attribution | `message`, `isStreaming`, `onCopy()`, `onRegenerate()` |
| `ChatComposer` | Auto-growing textarea, `Short (64)` / `Medium (128)` / `Long (192)` selector, current-turn token counter (`prompt / (512 - maxNew)`), `Send` / `Stop` button, unready prompt interception modal/inline prompt | `draft`, `maxNewTokens`, `loadState`, `isGenerating`, `estimatedTokens` |
| `PlaygroundPanel` | Dedicated `/playground` route reusing the shared inference worker: exact formatted prompt preview (`Question: <q>\nAnswer:`), token ID/count inspector, length preset, TTFT/tok/s readout, optional stop/diagnostic view (no advanced hyperparameter wall by default) | `draft`, `maxNewTokens`, `formattedPrompt`, `tokenIds`, `lastTiming` |
| `LimitationsPopover` | Concise summary of Exp-1b benchmark findings (`science`, `gsm8k 0/100 genuine`, repetition caveats) linking to `/benchmarks` | `open` |
| `ResearchCharts` | Data-driven Recharts visualizations bound strictly to checked JSON artifacts in `web/src/data/verified/` | `dataset` (no inline mock arrays) |

---

## 5. Interactive States Matrix (Empty, Loading, Ready, Generating, Error)

| UI State | Trigger / Condition | Composer Behavior | Primary Visual Feedback |
| :--- | :--- | :--- | :--- |
| **`NOT_LOADED` (Empty / First Visit)** | Initial load, no active session in ORT worker | Composer visible & focusable; placeholder explains *"Load NEXUS to run locally (~XX MB)"*. Submitting a prompt while `NOT_LOADED` pauses submission, retains draft text, and highlights an explicit **"Load NEXUS & Send"** / **"Load Model"** prompt (never downloads silently). | Welcome screen: tagline *"An independently built language model."*, 4 suggested prompts (e.g., photosynthesis, binary search, prime number, water cycle), explicit **Load NEXUS** button, experimental warning. |
| **`CHECKING_DEVICE`** | Visitor clicks `Load NEXUS` | Disabled/queued (`Loading...`) | Checks WebAssembly, WebGPU availability, IndexedDB/Cache API, and device memory heuristic (`navigator.deviceMemory`). Shows unsupported or high-risk mobile warning if insufficient. |
| **`DOWNLOADING`** | Uncached ONNX/tokenizer fetch from pinned HF Hub rev | Draft preserved; Send disabled | Progress bar using `Content-Length` if provided by CORS headers; if `Content-Length` is opaque/missing, displays honest **"Downloading model artifact... (indeterminate)"** + fetched MB rather than fake percentage. Includes **Cancel** button (`AbortController`). |
| **`VERIFYING`** | Download complete or Cache Hit | Draft preserved; Send disabled | `"Verifying SHA-256 checksum..."` via WebCrypto before creating ORT session. |
| **`INITIALIZING`** | Checksum verified | Draft preserved; Send disabled | `"Initializing WASM / WebGPU runtime..."` inside Web Worker. Prevents duplicate concurrent init calls via singleton lock. |
| **`READY`** | ORT session + tokenizer initialized | `Send` enabled (`<= 512` context budget checked) | Green/accent status pill: `Ready · WASM` (or `WebGPU`) + loaded model badge (`Exp-1b · 17.46M`). |
| **`GENERATING`** | User submits prompt | `Send` replaced by prominent **Stop Generation** button; concurrency locked | Incremental decoded token streaming, disabled `Regenerate`/`Delete active thread` during generation. Cancellation is checked between steps and may wait for the current ONNX operation to finish; tensors/resources dispose on finish, error, and cancel. Single-turn notice states prior turns are display-only and never sent to the model. |
| **`ERROR`** | Network failure, CORS block, SHA-256 mismatch, OOM, runtime trap | Draft preserved; `Send` disabled until recovered | Explicit category (`Network`, `Checksum Mismatch`, `Browser Memory / OOM`, `Unsupported Runtime`) + **Retry Load** / **Clear Model Cache** action. Zero external API fallback. |

---

## 6. Theme, Typography & Accessibility

- **Color System:**
  - **Dark (default):** Deep obsidian neutral background (`#0B0D10`), elevated surface (`#12161C`), subtle border (`rgba(255,255,255,0.08)`), high-contrast primary text (`#F3F4F6`), muted secondary (`#9CA3AF`), restrained steel-blue accent (`#3B82F6` / `#60A5FA`).
  - **Light:** Warm off-white (`#FAFAFA`), card white (`#FFFFFF`), border (`#E5E7EB`), ink text (`#111827`).
  - Zero neon cyberpunk glows, zero decorative fake telemetry widgets, `>= 4.5:1` WCAG AA contrast on body text and buttons.
- **Typography:** Clean geometric/humanist sans (`Inter` or system UI stack) for chat & prose + monospace (`JetBrains Mono` or system mono) for token counts, SHA-256 hashes, config tables, and code snippets.
- **Accessibility:** Full keyboard navigation (`Tab`, `Enter` to send, `Shift+Enter` newline, `Escape` closes mobile drawer/modals), `aria-live="polite"` on loading state transitions and assistant completion status, `prefers-reduced-motion` disables Framer Motion transitions.

---

## 7. Suggested Initial Prompts (Experimental Examples Only)

Suggested prompts on `/` illustrate how visitors can probe the experimental model — they are **not** guarantees of correctness or proof of reliable subject-matter competence (small diagnostic evaluations like `stage6a_v2` show high variance, repetition, and frequent factual errors across all domains, and genuine multi-step math accuracy stands at `0/100` on `gsm8k_test[:100]`):
1. `"What is photosynthesis?"` *(Experimental biology prompt; still verify output carefully)*
2. `"In mathematics, define a prime number."` *(Experimental definition prompt)*
3. `"Explain the difference between RAM and storage."` *(Experimental computer science prompt)*
4. `"Explain the water cycle."` *(Experimental science prompt; may show repetition or errors)*

Warn visitors visibly in the chat interface that NEXUS Gen-0 can produce incorrect, incomplete, or repetitive answers on any topic. Do **not** present multi-step math word problems (`gsm8k`) as reliable showcase prompts.
