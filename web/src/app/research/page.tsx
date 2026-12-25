import Link from "next/link";
import React from "react";

import rawData from "../../data/verified/nexus_data.json";

const TIMELINE = [
  {
    id: "Stage-1",
    title: "STEM-v3 pretraining baseline",
    meta: "18,000 steps · ~54.1M tokens · 17,465,088 params",
    summary:
      "Decoder-only Transformer pretrained from scratch on OpenStax, Khan Academy, auto_math_text, and FineWeb-Edu subsets using an 8,000-token ByteLevel BPE tokenizer.",
    outcome: "Stage-1 val loss 2.9604 (PPL 19.30). Preserved as immutable initialization checkpoint.",
    hash: rawData.artifacts.stage1CheckpointSha256,
  },
  {
    id: "Exp-0",
    title: "Stage-3 SFT baseline (grounded)",
    meta: "2,000 steps · 19,122 train rows · 1,997 grounded contexts",
    summary:
      "Initial SFT mix of SmolTalk, GSM8K, and STEM replay with retrieved grounding passages attached to ~10% of rows.",
    outcome:
      "Best val loss 1.4791 (PPL 4.39) on its own split; Stage-1 retention degraded to PPL 28.63 and irrelevant retrieved context distracted outputs.",
    hash: "Historical Drive baseline (Stage-3)",
  },
  {
    id: "Exp-1a",
    title: "Grounded-context removal",
    meta: "2,000 steps · 19,122 train rows · 0 grounded contexts",
    summary:
      "Controlled ablation (--grounded-fraction 0.0) stripping 1,997 grounded contexts while preserving exact question-answer supervision and ungrounded rows.",
    outcome:
      "Val loss 1.4752 (PPL 4.37) on same split; Stage-1 retention PPL 30.09. GSM8K hardened exact match 2/100 (0/100 genuine multi-step solutions).",
    hash: "Isolated Drive run exp1a_no_ground_run",
  },
  {
    id: "Exp-1b",
    title: "Curated SmolTalk & rebalance (provisional Gen-0)",
    meta: "2,000 steps · SmolTalk ≤50% supervised tokens · dedup + decontam",
    summary:
      "Category filtering (information-seeking, reasoning, math), deterministic question-only deduplication (2,359 dropped), and evaluation decontamination (5 dropped). Initialized from Stage-1.",
    outcome:
      "Selected as provisional Gen-0 candidate for lower repetition (GSM8K repeat-4g 0.508 vs 0.584; stage6a_v2 Mode A repeat-4g 0.480). Genuine GSM8K solving remains 0/100; Stage-1 retention PPL 31.99.",
    hash: rawData.artifacts.exp1bCheckpointSha256,
  },
  {
    id: "Exp-1c v2",
    title: "Math drills and calculation tag repair",
    meta: "2,000 steps · +3,000 synthetic math drills · parser fix 71afead",
    summary:
      "Added synthetic arithmetic drills and repaired GSM8K currency-stutter formatting (= $<<...>>), audited row-by-row before training.",
    outcome:
      "Negative result on GSM8K: exact match dropped 2/100 → 0/100 (0/100 genuine arithmetic), Stage-1 retention PPL 32.16. Not promoted to Gen-0.",
    hash: "Isolated Drive run exp1c_math_sft_run",
  },
];

const DATASETS = [
  {
    name: "HuggingFaceTB/cosmopedia (openstax, khanacademy, auto_math_text)",
    stage: "Stage-1 pretrain & STEM replay",
    license: "Apache-2.0 (SHA unpinned)",
  },
  {
    name: "HuggingFaceFW/fineweb-edu (sample-10BT, score >= 3.5)",
    stage: "Stage-1 pretrain & STEM replay",
    license: "ODC-By-1.0 + CC ToU (legal review open)",
  },
  {
    name: "HuggingFaceTB/smoltalk (smol-magpie-ultra)",
    stage: "Stage-2 / Exp-1b SFT (Built with Llama)",
    license: "Apache-2.0 · Llama 3.1 1.b.i review open",
  },
  {
    name: "openai/gsm8k (main)",
    stage: "SFT & gsm8k_test[:100] eval",
    license: "MIT (Copyright (c) 2021 OpenAI)",
  },
  {
    name: "NEXUS synthetic math drills",
    stage: "Exp-1c v2 only (not in Gen-0)",
    license: "Project-generated",
  },
];

export default function ResearchPage() {
  return (
    <article className="mx-auto w-full max-w-[800px] space-y-12 px-4 py-10 sm:px-6">
      <header className="space-y-2 border-b pb-6" style={{ borderColor: "var(--border)" }}>
        <h1 className="text-[26px] font-semibold tracking-[-0.025em]">Research history</h1>
        <p className="text-[15px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Every controlled experiment from Stage-1 pretraining through Exp-1c v2, including
          regressions and negative findings. No result is hidden or overstated.
        </p>
      </header>

      <section className="space-y-2">
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Experiment timeline</h2>
        <div className="divide-y" style={{ borderColor: "var(--border)" }}>
          {TIMELINE.map((item) => (
            <div key={item.id} className="py-5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-[15px] font-semibold">
                  <span className="mr-2 font-mono text-[13px]" style={{ color: "var(--ink-muted)" }}>
                    {item.id}
                  </span>
                  {item.title}
                </h3>
                <span className="font-mono text-[12px]" style={{ color: "var(--ink-muted)" }}>
                  {item.meta}
                </span>
              </div>
              <p className="mt-2 text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
                {item.summary}
              </p>
              <p className="mt-1.5 text-[14px] leading-relaxed" style={{ color: "var(--ink-primary)" }}>
                <strong>Result:</strong> {item.outcome}
              </p>
              <p className="mt-1.5 break-all font-mono text-[11px]" style={{ color: "var(--ink-muted)" }}>
                {item.hash}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section className="space-y-3 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Negative results and limits</h2>
        <div className="space-y-3 text-[14px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          <p>
            <strong style={{ color: "var(--ink-primary)" }}>Catastrophic forgetting:</strong> Every
            SFT run raised perplexity on the identical 2,750,464-token Stage-1 validation shard
            (19.30 → 28.63 → 30.09 → 31.99 → 32.16).
          </p>
          <p>
            <strong style={{ color: "var(--ink-primary)" }}>Multi-step arithmetic ceiling:</strong>{" "}
            Genuine arithmetic solving on <code>gsm8k_test[:100]</code> is 0/100 across Exp-1a,
            Exp-1b, and Exp-1c v2. The 2/100 exact matches in Exp-1a and Exp-1b were accidental
            guess or echo coincidences.
          </p>
          <p>
            <strong style={{ color: "var(--ink-primary)" }}>Non-comparable SFT val loss:</strong>{" "}
            Exp-1b validation PPL (5.77) cannot be compared directly to Exp-1a (4.37) or Exp-1c v2
            (5.23) because each run evaluates on a different validation split.
          </p>
        </div>
      </section>

      <section className="space-y-3 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Datasets and licensing</h2>
        <p className="text-[13px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Published dataset licenses and build manifests are verified (zero{" "}
          <code>Simple English Wikipedia</code> in Gen-0 <code>Exp-1b</code>). Historical Hugging
          Face commit SHAs were unpinned (<code>revision: null</code>). Overall model-weight
          redistribution legal status remains{" "}
          <strong style={{ color: "var(--status-warn)" }}>unverified</strong> due to open Meta
          Llama 3.1 Section 1.b.i transitive naming and Common Crawl third-party webpage / Section 9
          questions. See <code>docs/DATA_CARD.md</code> and <code>docs/THIRD_PARTY_NOTICES.md</code>.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                <th className="py-2 pr-4 font-medium">Dataset</th>
                <th className="py-2 pr-4 font-medium">Usage</th>
                <th className="py-2 font-medium">License status</th>
              </tr>
            </thead>
            <tbody>
              {DATASETS.map((d) => (
                <tr key={d.name} className="border-b" style={{ borderColor: "var(--border)" }}>
                  <td className="py-2.5 pr-4 font-mono text-[12px]">{d.name}</td>
                  <td className="py-2.5 pr-4" style={{ color: "var(--ink-secondary)" }}>
                    {d.stage}
                  </td>
                  <td className="py-2.5 whitespace-nowrap" style={{ color: "var(--ink-secondary)" }}>
                    {d.license}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="flex flex-wrap gap-5 border-t pt-6 text-[13px]" style={{ borderColor: "var(--border)" }}>
        <Link href="/benchmarks/" className="font-medium underline underline-offset-4" style={{ color: "var(--accent)" }}>
          View benchmarks
        </Link>
        <Link href="/architecture/" className="hover:underline" style={{ color: "var(--ink-secondary)" }}>
          Inspect architecture
        </Link>
      </div>
    </article>
  );
}
