import React from "react";

import {
  BrowserSpeedupChart,
  SamplingTradeoffChart,
  Stage1RetentionChart,
  Stage6aComparisonChart,
  TrainingLossChart,
} from "../../components/charts/BenchmarkCharts.tsx";
import rawData from "../../data/verified/nexus_data.json";

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

export default function BenchmarksPage() {
  const s6a = rawData.stage6a.rep1_12;
  const s6a10 = rawData.stage6a.rep1_0;

  return (
    <div className="mx-auto w-full max-w-[960px] space-y-12 px-4 py-10 sm:px-6">
      <header className="space-y-2 border-b pb-6" style={{ borderColor: "var(--border)" }}>
        <h1 className="text-[26px] font-semibold tracking-[-0.025em]">Benchmarks</h1>
        <p className="max-w-[680px] text-[15px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
          Metrics extracted directly from verified training logs, <code>stage6a_v2</code> audits,{" "}
          <code>gsm8k_test[:100]</code> evaluations, and desktop Chrome{" "}
          {rawData.browserPerf.browserVersion} WASM measurements.
        </p>
      </header>

      <section className="space-y-4">
        <div className="space-y-1">
          <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Training and validation loss</h2>
          <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
            Validation splits differ across Exp-1a (PPL 4.37), Exp-1b (PPL 5.77), and Exp-1c v2
            (PPL 5.23). Cross-run validation loss is not directly comparable.
          </p>
        </div>
        <TrainingLossChart />
      </section>

      <section className="grid gap-10 border-t pt-8 lg:grid-cols-2" style={{ borderColor: "var(--border)" }}>
        <div className="space-y-4">
          <div className="space-y-1">
            <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Stage-1 retention (apples-to-apples)</h2>
            <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
              Identical 2,750,464-token Stage-1 validation shard.
            </p>
          </div>
          <Stage1RetentionChart />
          <table className="w-full border-collapse text-left text-[13px] tabular-nums">
            <thead>
              <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                <th className="py-1.5 font-medium">Run</th>
                <th className="py-1.5 font-medium">Val loss</th>
                <th className="py-1.5 font-medium">PPL</th>
              </tr>
            </thead>
            <tbody>
              {rawData.stage1Retention.map((r) => (
                <tr key={r.run} className="border-b" style={{ borderColor: "var(--border)" }}>
                  <td className="py-1.5">{r.run}</td>
                  <td className="py-1.5 font-mono text-[12px]">{r.valLoss.toFixed(4)}</td>
                  <td className="py-1.5 font-mono text-[12px]">{r.ppl.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="space-y-4">
          <div className="space-y-1">
            <h2 className="text-[17px] font-semibold tracking-[-0.015em]">GSM8K test (n=100)</h2>
            <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
              Hardened numeric extraction vs manual verification of derivation validity.
            </p>
          </div>
          <table className="w-full border-collapse text-left text-[13px] tabular-nums">
            <thead>
              <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                <th className="py-2 font-medium">Run</th>
                <th className="py-2 font-medium">Hardened EM</th>
                <th className="py-2 font-medium">Genuine</th>
                <th className="py-2 font-medium">EOS</th>
                <th className="py-2 font-medium">Repeat 4-g</th>
              </tr>
            </thead>
            <tbody>
              {rawData.gsm8kTest100.map((r) => (
                <tr key={r.run} className="border-b" style={{ borderColor: "var(--border)" }}>
                  <td className="py-2 font-medium">{r.run}</td>
                  <td className="py-2 font-mono text-[12px]">{r.hardenedExact}/100</td>
                  <td className="py-2 font-mono text-[12px]" style={{ color: "var(--status-err)" }}>
                    {r.genuineSolutions}/100
                  </td>
                  <td className="py-2 font-mono text-[12px]">{pct(r.eosRate)}</td>
                  <td className="py-2 font-mono text-[12px]">{r.repeat4gram.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-[13px] leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
            The 2/100 exact matches in Exp-1a and Exp-1b were accidental echo or guess
            coincidences. Genuine multi-step arithmetic accuracy is <strong>0/100</strong> for all
            three runs.
          </p>
        </div>
      </section>

      <section className="space-y-4 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <div className="space-y-1">
          <h2 className="text-[17px] font-semibold tracking-[-0.015em]">stage6a_v2 Mode A (rep=1.12, n=27)</h2>
          <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
            Closed-book educational, science, math, CS, and instruction-following suite. Mode B
            supplies verified reference context.
          </p>
        </div>
        <Stage6aComparisonChart />
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px] tabular-nums">
            <thead>
              <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                <th className="py-2 pr-4 font-medium">Run / setting</th>
                <th className="py-2 pr-4 font-medium">Correctness</th>
                <th className="py-2 pr-4 font-medium">Relevance</th>
                <th className="py-2 pr-4 font-medium">Fluency</th>
                <th className="py-2 pr-4 font-medium">Repeat 4-g</th>
                <th className="py-2 pr-4 font-medium">Loop rate</th>
                <th className="py-2 font-medium">EOS</th>
              </tr>
            </thead>
            <tbody>
              {[
                { label: "Exp-1a · Mode A (rep=1.0)", m: s6a10.exp1a.mode_a },
                { label: "Exp-1b · Mode A (rep=1.0)", m: s6a10.exp1b.mode_a },
                { label: "Exp-1c v2 · Mode A (rep=1.0)", m: s6a10.exp1c_v2.mode_a },
                { label: "Exp-1a · Mode A (rep=1.12)", m: s6a.exp1a.mode_a },
                { label: "Exp-1b · Mode A (rep=1.12) · Gen-0", m: s6a.exp1b.mode_a },
                { label: "Exp-1c v2 · Mode A (rep=1.12)", m: s6a.exp1c_v2.mode_a },
                { label: "Exp-1b · Mode B (verified ctx, rep=1.12)", m: s6a.exp1b.mode_b },
              ].map((row) => (
                <tr key={row.label} className="border-b" style={{ borderColor: "var(--border)" }}>
                  <td className="py-2 pr-4 font-medium">{row.label}</td>
                  <td className="py-2 pr-4 font-mono text-[12px]">{pct(row.m.correctness)}</td>
                  <td className="py-2 pr-4 font-mono text-[12px]">{pct(row.m.relevance)}</td>
                  <td className="py-2 pr-4 font-mono text-[12px]">{pct(row.m.surfaceFluency)}</td>
                  <td className="py-2 pr-4 font-mono text-[12px]">{row.m.repeat4gram.toFixed(3)}</td>
                  <td className="py-2 pr-4 font-mono text-[12px]">{pct(row.m.loopRate)}</td>
                  <td className="py-2 font-mono text-[12px]">{pct(row.m.eosRate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="space-y-4 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <div className="space-y-1">
          <h2 className="text-[17px] font-semibold tracking-[-0.015em]">Sampling trade-off (Exp-1b, Mode A)</h2>
          <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
            Higher temperature reduces looping but raises off-topic hallucinations. No profile is
            validated for factual correctness.
          </p>
        </div>
        <SamplingTradeoffChart />
      </section>

      <section className="space-y-5 border-t pt-8" style={{ borderColor: "var(--border)" }}>
        <div className="space-y-1">
          <h2 className="text-[17px] font-semibold tracking-[-0.015em]">
            Browser inference (Chrome {rawData.browserPerf.browserVersion}, WASM SIMD 1-thread)
          </h2>
          <p className="text-[13px]" style={{ color: "var(--ink-secondary)" }}>
            Measured idle performance on math_01 (rep=1.12, greedy). Exact 8/8 greedy token parity
            preserved between KV-cache and stateless graphs.
          </p>
        </div>
        <BrowserSpeedupChart />
        <div className="grid gap-8 md:grid-cols-2">
          <div className="overflow-x-auto">
            <h3 className="mb-2 text-[13px] font-medium" style={{ color: "var(--ink-secondary)" }}>
              Length sweep (stateless vs KV cache)
            </h3>
            <table className="w-full border-collapse text-left text-[13px] tabular-nums">
              <thead>
                <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                  <th className="py-1.5 font-medium">Max tok</th>
                  <th className="py-1.5 font-medium">Stateless</th>
                  <th className="py-1.5 font-medium">KV cache</th>
                  <th className="py-1.5 font-medium">Speedup</th>
                </tr>
              </thead>
              <tbody>
                {rawData.browserPerf.statelessLengths.map((st, idx) => {
                  const kv = rawData.browserPerf.kvLengths[idx];
                  const ratio = kv ? (st.totalMs / kv.totalMs).toFixed(1) : "—";
                  return (
                    <tr key={st.maxNewTokens} className="border-b" style={{ borderColor: "var(--border)" }}>
                      <td className="py-1.5 font-mono text-[12px]">{st.maxNewTokens} ({st.generated})</td>
                      <td className="py-1.5 font-mono text-[12px]">{(st.totalMs / 1000).toFixed(2)}s</td>
                      <td className="py-1.5 font-mono text-[12px]">{kv ? `${(kv.totalMs / 1000).toFixed(2)}s` : "—"}</td>
                      <td className="py-1.5 font-mono text-[12px] font-medium">{ratio}×</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="overflow-x-auto">
            <h3 className="mb-2 text-[13px] font-medium" style={{ color: "var(--ink-secondary)" }}>
              KV prompt-length sweep (64 max tok)
            </h3>
            <table className="w-full border-collapse text-left text-[13px] tabular-nums">
              <thead>
                <tr className="border-b" style={{ borderColor: "var(--border-strong)", color: "var(--ink-muted)" }}>
                  <th className="py-1.5 font-medium">Prompt tok</th>
                  <th className="py-1.5 font-medium">TTFT</th>
                  <th className="py-1.5 font-medium">Decode med</th>
                  <th className="py-1.5 font-medium">tok/s</th>
                </tr>
              </thead>
              <tbody>
                {rawData.browserPerf.kvPromptSweep.map((p) => (
                  <tr key={p.promptLen} className="border-b" style={{ borderColor: "var(--border)" }}>
                    <td className="py-1.5 font-mono text-[12px]">{p.promptLen}</td>
                    <td className="py-1.5 font-mono text-[12px]">{p.ttftMs} ms</td>
                    <td className="py-1.5 font-mono text-[12px]">{p.decodeMedianMs} ms</td>
                    <td className="py-1.5 font-mono text-[12px]">{p.tokensPerSec.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <p className="text-[12px]" style={{ color: "var(--ink-muted)" }}>
          Desktop Chrome only; Firefox, Safari, and mobile devices are untested. Worker WASM peak
          RSS is not directly exposed by standard browser heap APIs.
        </p>
      </section>
    </div>
  );
}
