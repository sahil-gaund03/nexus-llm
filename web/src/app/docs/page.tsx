import React from "react";

import { NEXUS_GEN0_RELEASE_CONFIG } from "../../config/releaseArtifacts.ts";

export default function DocsPage() {
  const cfg = NEXUS_GEN0_RELEASE_CONFIG;

  return (
    <article className="mx-auto w-full max-w-[740px] space-y-10 px-4 py-10 sm:px-6">
      <header className="space-y-4 border-b pb-6" style={{ borderColor: "var(--border)" }}>
        <h1 className="text-[26px] font-semibold tracking-[-0.025em]">Documentation</h1>
        <nav className="flex flex-wrap gap-x-5 gap-y-2 text-[13px]" style={{ color: "var(--ink-secondary)" }}>
          <a href="#model-card" className="hover:text-[var(--ink-primary)] hover:underline">Model card</a>
          <a href="#usage" className="hover:text-[var(--ink-primary)] hover:underline">Usage</a>
          <a href="#datasets" className="hover:text-[var(--ink-primary)] hover:underline">Datasets</a>
          <a href="#methodology" className="hover:text-[var(--ink-primary)] hover:underline">Evaluation</a>
          <a href="#privacy" className="hover:text-[var(--ink-primary)] hover:underline">Privacy & security</a>
          <a href="#roadmap" className="hover:text-[var(--ink-primary)] hover:underline">Roadmap</a>
        </nav>
      </header>

      <section id="model-card" className="scroll-mt-16 space-y-2.5">
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Model card — Gen-0 v0.1 (Exp-1b)</h2>
        <div className="space-y-2.5 text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          <p>
            <strong style={{ color: "var(--ink-primary)" }}>Identity:</strong>{" "}
            <code>{cfg.modelName}</code> / run <code>{cfg.candidateRun}</code> (17,465,088
            parameters, FP32 ONNX, SHA-256 prefix{" "}
            <code>{cfg.kvModel.expectedSha256.slice(0, 12)}…</code>).
          </p>
          <p>
            <strong style={{ color: "var(--ink-primary)" }}>Intended use:</strong> Educational
            demonstration and transparent inspection of a small language model trained from scratch
            and executed client-side via WebAssembly.
          </p>
          <p>
            <strong style={{ color: "var(--ink-primary)" }}>Out of scope:</strong> Factual lookup,
            medical/legal/financial advice, coding assistance, multi-turn conversation, and
            multi-step arithmetic reasoning (0/100 genuine GSM8K solutions).
          </p>
        </div>
      </section>

      <section id="usage" className="scroll-mt-16 space-y-2.5 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Usage guide</h2>
        <ul className="list-disc space-y-1.5 pl-5 text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          <li>Click <strong style={{ color: "var(--ink-primary)" }}>Load NEXUS</strong> explicitly. Zero weights download on initial load.</li>
          <li>Chat stores conversation history locally in IndexedDB for display only. Each request strictly sends a single-turn prompt (<code>Question: … \nAnswer:</code>).</li>
          <li>Playground exposes formatted prompts, the KV-cache/stateless engine toggle, and experimental sampling controls.</li>
          <li>The public Hugging Face artifact revision URL awaits Gate 3 approval. Unpinned static builds display an availability notice instead of calling external APIs.</li>
        </ul>
      </section>

      <section id="datasets" className="scroll-mt-16 space-y-2.5 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Datasets and licensing</h2>
        <p className="text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Training and evaluation draw from Cosmopedia (OpenStax, Khan Academy, auto_math_text),
          FineWeb-Edu (sample-10BT), SmolTalk, and GSM8K. License compliance is{" "}
          <strong style={{ color: "var(--status-warn)" }}>pending verification</strong> against exact
          dataset revisions and upstream licenses before public artifact release.
        </p>
      </section>

      <section id="methodology" className="scroll-mt-16 space-y-2.5 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Evaluation methodology</h2>
        <p className="text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Primary qualitative benchmarks use <code>stage6a_v2</code> (n=27 prompts across science,
          math, CS, general knowledge, and instruction following) in Mode A (closed-book) and Mode B
          (verified reference context). Math derivation validity uses <code>gsm8k_test[:100]</code>{" "}
          with repo and hardened extractors plus manual inspection. Cross-run retention uses the
          identical 2,750,464-token Stage-1 validation shard.
        </p>
      </section>

      <section id="privacy" className="scroll-mt-16 space-y-3 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Privacy and security</h2>
        <p className="text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          <strong style={{ color: "var(--ink-primary)" }}>
            Client-side inference and local conversation storage:
          </strong>{" "}
          NEXUS does not transmit prompts or completions to its own servers or third-party
          inference services. No prompt telemetry or external LLM fallback exists. (We do not claim
          browser-stored data can never leave your device due to extensions, OS backups, or browser
          sync outside application control.)
        </p>
        <ul className="list-disc space-y-1.5 pl-5 text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          <li><strong style={{ color: "var(--ink-primary)" }}>Remote Markdown images disabled:</strong> Model-generated image syntax renders inert placeholder text.</li>
          <li><strong style={{ color: "var(--ink-primary)" }}>Safe HTML rendering:</strong> Raw HTML is not parsed (<code>rehype-raw</code> excluded; no <code>dangerouslySetInnerHTML</code>).</li>
          <li><strong style={{ color: "var(--ink-primary)" }}>SHA-256 verification:</strong> Artifacts are verified via WebCrypto before session creation.</li>
          <li><strong style={{ color: "var(--ink-primary)" }}>Cancellation and disposal:</strong> Checked between decode steps; ONNX tensors are disposed on success, error, and cancel paths.</li>
          <li><strong style={{ color: "var(--ink-primary)" }}>Storage risks:</strong> Local IndexedDB chats and Cache API binaries may be evicted, cleared, or accessed on shared devices.</li>
        </ul>
      </section>

      <section id="roadmap" className="scroll-mt-16 space-y-2.5 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Release notes and roadmap</h2>
        <p className="text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Gen-0 v0.1 runs locally with the Phase 2C KV-cache worker and Phase 3.1 dependency
          remediation. Hugging Face upload, live Cloudflare deployment, model scaling, quantization,
          WebGPU, and multi-turn training remain gated or out of scope for Gen-0.
        </p>
      </section>
    </article>
  );
}
