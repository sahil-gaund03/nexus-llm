import React from "react";

import { NEXUS_GEN0_RELEASE_CONFIG } from "../../config/releaseArtifacts.ts";

const SPEC_ROWS = [
  ["Model family", "nexus-20m (decoder-only Transformer)"],
  ["Parameters", "17,465,088 (~17.47M)"],
  ["Layers / heads", "8 layers / 6 attention heads (head_dim = 64)"],
  ["Hidden / FFN dim", "d_model = 384 / d_ff = 1,536"],
  ["Activation / norm", "GELU / LayerNorm (Pre-LN)"],
  ["Positional encoding", "Learned embeddings (weight tying enabled)"],
  ["Context length", "512 tokens (strictly enforced, no silent truncation)"],
  ["Vocabulary", "8,000 ByteLevel BPE tokens (EOS = 3, BOS = 2, PAD = 0)"],
  ["Prompt format", "Question: {question.trim()}\\nAnswer: (single-turn only)"],
  ["ONNX precision", "FP32 (no quantization, no weight deduplication)"],
  ["Browser runtime", "ONNX Runtime Web 1.31.1 · WASM SIMD single-threaded"],
];

const FSM_STATES = [
  ["NOT_LOADED", "Zero network requests on page load. Explicit user action required."],
  ["CHECKING_DEVICE", "Validates Cache API availability and browser WASM capabilities."],
  ["DOWNLOADING", "Streams tokenizer and ONNX binary with progress and cancel support."],
  ["VERIFYING", "Computes WebCrypto SHA-256 against app-pinned digest before init."],
  ["INITIALIZING", "Creates isolated single-threaded WASM InferenceSession in Web Worker."],
  ["READY", "Accepts single-turn generation; each request resets KV state."],
  ["ERROR", "Rejects tamper or network mismatch; allows retry or Cache API clear."],
];

export default function ArchitecturePage() {
  const cfg = NEXUS_GEN0_RELEASE_CONFIG;

  return (
    <article className="mx-auto w-full max-w-[820px] space-y-12 px-4 py-10 sm:px-6">
      <header className="space-y-2 border-b pb-6" style={{ borderColor: "var(--border)" }}>
        <h1 className="text-[26px] font-semibold tracking-[-0.025em]">Architecture</h1>
        <p className="text-[15px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Client-side inference combining a custom TypeScript ByteLevel BPE tokenizer, Cache API
          SHA-256 verification, and a dedicated Web Worker executing FP32 KV-cache ONNX graphs.
        </p>
      </header>

      <section className="space-y-3">
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Transformer specification</h2>
        <table className="w-full border-collapse text-left text-[13px]">
          <tbody>
            {SPEC_ROWS.map(([k, v]) => (
              <tr key={k} className="border-b" style={{ borderColor: "var(--border)" }}>
                <th className="w-[38%] py-2.5 pr-4 font-normal" style={{ color: "var(--ink-muted)" }}>
                  {k}
                </th>
                <td className="py-2.5 font-mono text-[12px]" style={{ color: "var(--ink-primary)" }}>
                  {v}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="space-y-3 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Inference pipeline</h2>
        <ol className="divide-y text-[14px]" style={{ borderColor: "var(--border)" }}>
          {[
            ["1. Single-turn prompt", "Only the active question is sent; saved conversation history is excluded."],
            ["2. TypeScript tokenizer", "Custom ByteLevel BPE with 45/45 golden-vector parity against Python tokenizers==0.22.2."],
            ["3. Verified loader", "Streams artifacts, caches via Cache API, and validates SHA-256 before session creation."],
            ["4. Web Worker", "Executes KV-cache prefill/decode with macrotask cancel yields. Stateless graph remains available as fallback."],
            ["5. Safe rendering", "Streams Markdown via react-markdown without raw HTML or remote images."],
          ].map(([title, desc]) => (
            <li key={title} className="flex flex-col gap-0.5 py-3 sm:flex-row sm:gap-6">
              <span className="w-48 shrink-0 font-medium" style={{ color: "var(--ink-primary)" }}>
                {title}
              </span>
              <span style={{ color: "var(--ink-secondary)" }}>{desc}</span>
            </li>
          ))}
        </ol>
      </section>

      <section className="space-y-3 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Loader state machine (7 states)</h2>
        <table className="w-full border-collapse text-left text-[13px]">
          <tbody>
            {FSM_STATES.map(([name, desc]) => (
              <tr key={name} className="border-b" style={{ borderColor: "var(--border)" }}>
                <th className="w-44 py-2 pr-4 font-mono text-[12px] font-medium" style={{ color: "var(--ink-primary)" }}>
                  {name}
                </th>
                <td className="py-2" style={{ color: "var(--ink-secondary)" }}>
                  {desc}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="space-y-3 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">App-pinned artifact digests</h2>
        <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
          Compiled into <code>web/src/config/releaseArtifacts.ts</code> and verified before ONNX
          Runtime initialization.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                <th className="py-2 pr-4 font-medium">Artifact</th>
                <th className="py-2 pr-4 font-medium">Size</th>
                <th className="py-2 font-medium">SHA-256</th>
              </tr>
            </thead>
            <tbody>
              {[
                { label: cfg.kvModel.filename, bytes: cfg.kvModel.expectedBytes, sha: cfg.kvModel.expectedSha256 },
                { label: cfg.statelessModel.filename, bytes: cfg.statelessModel.expectedBytes, sha: cfg.statelessModel.expectedSha256 },
                { label: cfg.tokenizer.filename, bytes: cfg.tokenizer.expectedBytes, sha: cfg.tokenizer.expectedSha256 },
                { label: "Exp-1b best_val.pt (reference)", bytes: null, sha: cfg.sourceCheckpointSha256 },
              ].map((a) => (
                <tr key={a.label} className="border-b" style={{ borderColor: "var(--border)" }}>
                  <td className="py-2.5 pr-4 font-mono">{a.label}</td>
                  <td className="py-2.5 pr-4 font-mono whitespace-nowrap tabular-nums" style={{ color: "var(--ink-secondary)" }}>
                    {a.bytes ? `${(a.bytes / (1024 * 1024)).toFixed(2)} MiB` : "—"}
                  </td>
                  <td className="py-2.5 font-mono break-all" style={{ color: "var(--ink-secondary)" }}>
                    {a.sha}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </article>
  );
}
