"use client";

import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import rawData from "../../data/verified/nexus_data.json";

const tooltipStyle: React.CSSProperties = {
  backgroundColor: "var(--bg-elevated)",
  border: "1px solid var(--border-strong)",
  borderRadius: "6px",
  fontSize: "12px",
  color: "var(--ink-primary)",
  boxShadow: "none",
};

const axisTick = { fill: "var(--ink-muted)", fontSize: 11 };
const gridStroke = "rgba(128, 128, 128, 0.16)";

export function TrainingLossChart() {
  const [mode, setMode] = useState<"train" | "val">("train");

  const data = useMemo(() => {
    const curves = rawData.trainingCurves;
    const byStep = new Map<
      number,
      { step: number; exp1a?: number; exp1b?: number; exp1c_v2?: number }
    >();
    const keys: Array<"exp1a" | "exp1b" | "exp1c_v2"> = ["exp1a", "exp1b", "exp1c_v2"];
    for (const key of keys) {
      if (mode === "train") {
        for (const p of curves[key].train) {
          const row = byStep.get(p.step) ?? { step: p.step };
          row[key] = p.ema50;
          byStep.set(p.step, row);
        }
      } else {
        for (const p of curves[key].val) {
          const row = byStep.get(p.step) ?? { step: p.step };
          row[key] = p.valLoss;
          byStep.set(p.step, row);
        }
      }
    }
    return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
  }, [mode]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
        <span style={{ color: "var(--ink-secondary)" }}>
          {mode === "train"
            ? "Smoothed training loss (EMA-50) over 2,000 SFT steps."
            : "Validation loss on each run's own split — not directly comparable across runs."}
        </span>
        <div className="flex items-center gap-4 text-[12px]">
          <button
            type="button"
            onClick={() => setMode("train")}
            className="border-b pb-0.5 transition-colors"
            style={{
              borderColor: mode === "train" ? "var(--ink-primary)" : "transparent",
              color: mode === "train" ? "var(--ink-primary)" : "var(--ink-muted)",
              fontWeight: mode === "train" ? 500 : 400,
            }}
          >
            Train EMA-50
          </button>
          <button
            type="button"
            onClick={() => setMode("val")}
            className="border-b pb-0.5 transition-colors"
            style={{
              borderColor: mode === "val" ? "var(--ink-primary)" : "transparent",
              color: mode === "val" ? "var(--ink-primary)" : "var(--ink-muted)",
              fontWeight: mode === "val" ? 500 : 400,
            }}
          >
            Run val loss
          </button>
        </div>
      </div>
      <div className="h-[260px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
            <CartesianGrid stroke={gridStroke} vertical={false} />
            <XAxis dataKey="step" tick={axisTick} axisLine={{ stroke: gridStroke }} tickLine={false} />
            <YAxis tick={axisTick} domain={["auto", "auto"]} axisLine={false} tickLine={false} />
            <Tooltip contentStyle={tooltipStyle} />
            <Legend wrapperStyle={{ fontSize: "12px" }} />
            <Line
              type="monotone"
              dataKey="exp1a"
              name="Exp-1a"
              stroke="#64748b"
              strokeWidth={1.75}
              dot={mode === "val"}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="exp1b"
              name="Exp-1b (Gen-0)"
              stroke="#2563eb"
              strokeWidth={2.25}
              dot={mode === "val"}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="exp1c_v2"
              name="Exp-1c v2"
              stroke="#d97706"
              strokeWidth={1.75}
              dot={mode === "val"}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function Stage1RetentionChart() {
  return (
    <div className="h-[240px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rawData.stage1Retention} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
          <CartesianGrid stroke={gridStroke} vertical={false} />
          <XAxis dataKey="run" tick={axisTick} axisLine={{ stroke: gridStroke }} tickLine={false} />
          <YAxis tick={axisTick} domain={[0, 36]} axisLine={false} tickLine={false} />
          <Tooltip contentStyle={tooltipStyle} />
          <Bar
            dataKey="ppl"
            name="Stage-1 val PPL (lower is better)"
            fill="#525252"
            radius={[3, 3, 0, 0]}
            isAnimationActive={false}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Stage6aComparisonChart() {
  const rows = useMemo(() => {
    const r = rawData.stage6a.rep1_12;
    const metrics: Array<{ key: keyof typeof r.exp1b.mode_a; label: string }> = [
      { key: "correctness", label: "Correctness" },
      { key: "relevance", label: "Relevance" },
      { key: "surfaceFluency", label: "Fluency" },
      { key: "coherence", label: "Coherence" },
      { key: "repeat4gram", label: "Repeat 4-g" },
      { key: "eosRate", label: "EOS" },
    ];
    return metrics.map((m) => ({
      metric: m.label,
      exp1a: Number(((r.exp1a.mode_a[m.key] as number) * 100).toFixed(1)),
      exp1b: Number(((r.exp1b.mode_a[m.key] as number) * 100).toFixed(1)),
      exp1c_v2: Number(((r.exp1c_v2.mode_a[m.key] as number) * 100).toFixed(1)),
    }));
  }, []);

  return (
    <div className="h-[260px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
          <CartesianGrid stroke={gridStroke} vertical={false} />
          <XAxis dataKey="metric" tick={axisTick} axisLine={{ stroke: gridStroke }} tickLine={false} />
          <YAxis tick={axisTick} unit="%" domain={[0, 100]} axisLine={false} tickLine={false} />
          <Tooltip contentStyle={tooltipStyle} formatter={(v) => `${v}%`} />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Bar dataKey="exp1a" name="Exp-1a" fill="#94a3b8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="exp1b" name="Exp-1b (Gen-0)" fill="#2563eb" radius={[3, 3, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="exp1c_v2" name="Exp-1c v2" fill="#d97706" radius={[3, 3, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function SamplingTradeoffChart() {
  const g = rawData.samplingComparisonExp1b.greedy;
  const s = rawData.samplingComparisonExp1b.candidateT06K25;
  const rows = [
    { metric: "Fluency", greedy: +(g.surface_fluency * 100).toFixed(1), sampled: +(s.surface_fluency * 100).toFixed(1) },
    { metric: "Coherence", greedy: +(g.coherence * 100).toFixed(1), sampled: +(s.coherence * 100).toFixed(1) },
    { metric: "Off-topic", greedy: +(g.off_topic_fluency_rate * 100).toFixed(1), sampled: +(s.off_topic_fluency_rate * 100).toFixed(1) },
    { metric: "Repeat 4-g", greedy: +(g.repeat_4gram * 100).toFixed(1), sampled: +(s.repeat_4gram * 100).toFixed(1) },
    { metric: "Loop rate", greedy: +(g.loop_rate * 100).toFixed(1), sampled: +(s.loop_rate * 100).toFixed(1) },
    { metric: "EOS", greedy: +(g.eos_completion_rate * 100).toFixed(1), sampled: +(s.eos_completion_rate * 100).toFixed(1) },
  ];

  return (
    <div className="h-[240px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
          <CartesianGrid stroke={gridStroke} vertical={false} />
          <XAxis dataKey="metric" tick={axisTick} axisLine={{ stroke: gridStroke }} tickLine={false} />
          <YAxis tick={axisTick} unit="%" domain={[0, 100]} axisLine={false} tickLine={false} />
          <Tooltip contentStyle={tooltipStyle} formatter={(v) => `${v}%`} />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Bar dataKey="greedy" name="Greedy (T=0.0, rep=1.12)" fill="#525252" radius={[3, 3, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="sampled" name="Candidate (T=0.6, k=25, rep=1.12)" fill="#2563eb" radius={[3, 3, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function BrowserSpeedupChart() {
  const rows = useMemo(
    () =>
      rawData.browserPerf.statelessLengths.map((st, idx) => {
        const kv = rawData.browserPerf.kvLengths[idx];
        return {
          label: `${st.maxNewTokens} max tok`,
          stateless: st.tokensPerSec,
          kv: kv?.tokensPerSec ?? 0,
        };
      }),
    [],
  );

  return (
    <div className="h-[240px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
          <CartesianGrid stroke={gridStroke} vertical={false} />
          <XAxis dataKey="label" tick={axisTick} axisLine={{ stroke: gridStroke }} tickLine={false} />
          <YAxis tick={axisTick} unit=" tok/s" axisLine={false} tickLine={false} />
          <Tooltip contentStyle={tooltipStyle} formatter={(v) => `${v} tok/s`} />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Bar dataKey="stateless" name="Stateless WASM" fill="#94a3b8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="kv" name="KV cache WASM" fill="#2563eb" radius={[3, 3, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
