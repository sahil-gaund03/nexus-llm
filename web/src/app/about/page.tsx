import Link from "next/link";
import React from "react";

export default function AboutPage() {
  return (
    <article className="mx-auto w-full max-w-[680px] space-y-8 px-4 py-10 sm:px-6">
      <header className="space-y-2 border-b pb-6" style={{ borderColor: "var(--border)" }}>
        <h1 className="text-[26px] font-semibold tracking-[-0.025em]">About</h1>
        <p className="text-[15px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          NEXUS is an independent, zero-budget research project exploring how a small language
          model trained from scratch runs inside a web browser with transparent evaluation.
        </p>
      </header>

      <ul className="space-y-3 text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
        <li>
          <strong style={{ color: "var(--ink-primary)" }}>Honest reporting.</strong> Weak scores,
          failed hypotheses, and negative results (including 0/100 genuine GSM8K solving) are
          published alongside working systems benchmarks.
        </li>
        <li>
          <strong style={{ color: "var(--ink-primary)" }}>Reproducible artifacts.</strong>{" "}
          Checkpoints, tokenizer, and ONNX exports are pinned by SHA-256 digests and verified
          client-side before execution.
        </li>
        <li>
          <strong style={{ color: "var(--ink-primary)" }}>No hidden APIs.</strong> Inference runs
          locally via WebAssembly. When artifacts are unavailable or fail verification, the app
          reports the error instead of forwarding prompts elsewhere.
        </li>
        <li>
          <strong style={{ color: "var(--ink-primary)" }}>Static architecture.</strong> Built for
          static export hosting with zero backend GPU servers or paid inference APIs.
        </li>
      </ul>

      <div className="flex flex-wrap gap-5 border-t pt-6 text-[13px]" style={{ borderColor: "var(--border)" }}>
        <a
          href="https://github.com/sahil-gaund03/nexus-llm"
          target="_blank"
          rel="noopener noreferrer"
          className="font-medium underline underline-offset-4"
          style={{ color: "var(--accent)" }}
        >
          GitHub repository
        </a>
        <Link href="/research/" className="hover:underline" style={{ color: "var(--ink-secondary)" }}>
          Research timeline
        </Link>
        <Link href="/docs/#privacy" className="hover:underline" style={{ color: "var(--ink-secondary)" }}>
          Privacy & security
        </Link>
      </div>
    </article>
  );
}
