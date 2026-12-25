# NEXUS Gen-0 — Phase 3.2 Design Audit & Design System

**Date:** 2026-12-24  
**Scope:** Full visual reconstruction of the NEXUS Gen-0 web application (`/` Chat first, then `/playground/`, `/research/`, `/benchmarks/`, `/architecture/`, `/docs/`, `/about/`).

---

## 1. Visual Audit of Prior Phase 3 UI (`before_*.png`)

Inspected directly via desktop dark (`1440×900`), desktop light (`1440×900`), and mobile dark (`390×844`) captures.

| Area | Specific Problem Observed | Action Taken |
| --- | --- | --- |
| **Header** | Gradient logo dot (`linear-gradient`); yellow pill badge `Experimental · 17.46M`; boxed active nav pill (`Chat`); bordered status pill (`• Not Loaded`); two separate bordered icon squares (theme + info). | Replace with flat `48px` header: solid monochrome mark + `NEXUS`, plain text nav (active = primary ink + hairline underline), compact inline status text + single quiet action, bare theme icon. Remove pill badge and redundant info icon popover. |
| **Sub-banner bar** | Redundant strip above messages (`Experimental client-side 17.46M SLM · Single-turn mode…`) that truncates awkwardly on mobile (`...`). | Remove bar completely. Express single-turn mode cleanly once inside welcome copy and `/docs/`. |
| **Welcome hero** | Floating eyebrow pill (`• NEXUS Gen-0 v0.1 · Provisional Exp-1b`), oversized landing-page heading (`An independently built language model.`), multi-line marketing paragraph, and duplicate 4-link row repeating header nav. | Replace with quiet centered wordmark (`NEXUS`), one subtitle (`An independently built experimental language model.`), and one concise honesty line. Remove eyebrow pill and duplicate link row. |
| **Model status card** | Large bordered box dominating the center of the viewport with bright orange developer text (`NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE`) and chunky indigo `Load NEXUS` button. | Replace with compact single-line status strip (`Model not loaded` + quiet monochrome `Load NEXUS` button + collapsible `Details` link for technical/Gate-3 revision info). |
| **Suggested prompts** | Four large rounded bordered cards with uppercase eyebrow label; bottom card clips on `390×844` mobile. | Replace with four understated clickable text rows separated only by hairline bottom borders (no boxes, no cards, no uppercase eyebrow). Clicking inserts or submits directly with zero fabricated response. |
| **Composer** | Bulky `rounded-2xl` box with heavy shadow, three bordered length pills (`Short (64)`, `Medium (128)`, `Long (192)`), monospace `budget: 384 tok`, and indigo `Send` button. | Rebuild as sleek single-surface input with flat subtle fill, hairline border, quiet inline length `<select>` (`64` / `128` / `192` tok), understated remaining budget label, and crisp compact monochrome `Send` (`ArrowUp`) / `Stop` (`Square`) button. |
| **Sidebar** | Bordered `New chat` button + separate bordered collapse square + uppercase `LOCAL HISTORY (DISPLAY ONLY)` + bordered `Clear all history` box + duplicate `Playground` link. | Simplify to flat rows, borderless icon controls, quiet sentence-case labels, hover-only rename/delete, and minimal `About` · `Privacy` footer links. |
| **Palette & accents** | Heavy blue-tinted slate surfaces (`#090B0F` / `#161B24`) and prominent purple-indigo buttons (`#6366F1`) reading like a generic AI template. | Shift to calm, true neutral monochrome surfaces (`#141414` dark / `#FFFFFF` light) with solid ink primary actions and restrained blue focus/link accent only. |

---

## 2. Design System Specification

### Typography
Single neutral system sans-serif stack (zero external font CDN requests) plus matching monospace for code and technical figures:
- `--font-sans`: `ui-sans-serif, system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif`
- `--font-mono`: `ui-monospace, "SFMono-Regular", "SF Mono", "Cascadia Code", Menlo, Consolas, monospace`
- Scale:
  - Page title / welcome wordmark: `26–28px`, weight `600`, tracking `-0.025em`, line-height `1.2`
  - Section heading: `16–18px`, weight `600`, tracking `-0.015em`
  - Body / conversation text: `15px`, weight `400`, line-height `1.65`, measure `<= 68ch`
  - Secondary / UI controls: `13px`, weight `400/500`
  - Meta / tabular numbers: `12px`, `font-variant-numeric: tabular-nums`

### Neutral Color Tokens (Light & Dark)
| Token | Dark Theme | Light Theme | Usage |
| --- | --- | --- | --- |
| `--bg-canvas` | `#141414` | `#ffffff` | Main page & chat background |
| `--bg-sidebar` | `#191919` | `#f7f7f7` | Collapsible history rail |
| `--bg-surface` | `#1e1e1e` | `#f5f5f5` | Composer, user bubble, code blocks |
| `--bg-hover` | `rgba(255,255,255,0.06)` | `rgba(0,0,0,0.045)` | Subtle row/control hover |
| `--border` | `rgba(255,255,255,0.09)` | `rgba(0,0,0,0.08)` | Hairline structural rules |
| `--border-strong` | `rgba(255,255,255,0.18)` | `rgba(0,0,0,0.16)` | Focus / input border |
| `--ink-primary` | `#ececec` | `#171717` | Primary text & headings |
| `--ink-secondary` | `#a3a3a3` | `#525252` | Supporting copy & nav |
| `--ink-muted` | `#737373` | `#737373` | Meta text, timestamps, placeholders |
| `--btn-primary-bg` | `#ececec` | `#171717` | Primary button fill |
| `--btn-primary-fg` | `#141414` | `#ffffff` | Primary button text |
| `--accent` | `#60a5fa` | `#2563eb` | Focus ring & inline links only |
| `--status-ok` | `#22c55e` | `#16a34a` | Model ready indicator dot |
| `--status-warn` | `#d97706` | `#b45309` | Subtle warnings (text/dot, no loud boxes) |
| `--status-err` | `#f43f5e` | `#dc2626` | Errors & Stop action |

### Spacing & Radius Rules
- Base unit: `4px` (`8 / 12 / 16 / 24 / 32 / 48` scale).
- Header height: `48px` (single hairline `border-b`).
- Sidebar width: `248px` (single hairline `border-r`).
- Reading / editorial column: `max-w-[740px]` on Chat/Docs/About; `max-w-[960px]` on Research/Architecture/Benchmarks/Playground.
- Border radius: `6px` buttons/inputs, `8px` code blocks/popovers, `16px` composer container (only rounded major surface on `/`), zero `rounded-full` pills on UI chrome.
- Zero gradients, zero glassmorphism, zero box shadows on resting surfaces, zero decorative icons or animations.

### Component Standards
- **Buttons:** Primary = solid neutral ink (`--btn-primary-bg` / `--btn-primary-fg`), no shadow, `6px` radius. Secondary = transparent with hairline border or pure text hover fill.
- **Suggested prompts:** Hairline-divided clickable rows directly on canvas; no card wrapper.
- **Secondary pages:** Editorial document layout — whitespace, typography, and hairline horizontal rules (`border-t`/`border-b`) replace boxed cards. Tables use clean bottom borders only.
