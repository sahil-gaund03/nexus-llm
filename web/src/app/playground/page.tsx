"use client";

import { Check, Copy, Play, Square } from "lucide-react";
import React, { useMemo, useState } from "react";

import { useNexus, type GenerationResult } from "../../components/providers/NexusProvider.tsx";
import { ModelStatusBanner } from "../../components/shared/ModelStatusBanner.tsx";
import { SafeMarkdown } from "../../components/shared/SafeMarkdown.tsx";
import { formatSftPrompt } from "../../inference/prompt.ts";

export default function PlaygroundPage() {
  const {
    loadState,
    engineMode,
    artifactSourceReady,
    loadedMetrics,
    isGenerating,
    loadModel,
    generateSingleTurn,
    stopGeneration,
  } = useNexus();

  const [question, setQuestion] = useState("What is photosynthesis?");
  const [maxNewTokens, setMaxNewTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.0);
  const [topK, setTopK] = useState(25);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.12);
  const [penaltyScope, setPenaltyScope] = useState<"generated" | "all">("generated");
  const [streamingText, setStreamingText] = useState("");
  const [streamTokens, setStreamTokens] = useState(0);
  const [result, setResult] = useState<GenerationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const formattedPrompt = useMemo(() => formatSftPrompt(question), [question]);

  const handleRun = async () => {
    setError(null);
    setResult(null);
    setStreamingText("");
    setStreamTokens(0);
    if (loadState !== "READY") {
      setError("Load NEXUS before running inference.");
      return;
    }
    try {
      const res = await generateSingleTurn(
        question,
        maxNewTokens,
        {
          temperature,
          topK: temperature > 0 && topK > 0 ? topK : null,
          repetitionPenalty,
          penaltyScope,
        },
        {
          onToken: (p) => {
            setStreamingText(p.text);
            setStreamTokens(p.tokens);
          },
        },
      );
      setResult(res);
      setStreamingText("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const displayOutput = isGenerating ? streamingText : result?.text ?? "";

  return (
    <div className="mx-auto w-full max-w-[960px] space-y-5 px-4 py-6 sm:px-6">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b pb-4" style={{ borderColor: "var(--border)" }}>
        <div className="space-y-1">
          <h1 className="text-[26px] font-semibold tracking-[-0.025em]">Playground</h1>
          <p className="text-[14px]" style={{ color: "var(--ink-secondary)" }}>
            Direct single-turn prompt testing and experimental sampling controls sharing the same
            browser worker.
          </p>
        </div>
        <div className="flex items-center gap-4 text-[13px]">
          <button
            type="button"
            disabled={isGenerating || !artifactSourceReady}
            onClick={() => void loadModel("kv").catch(() => undefined)}
            className="border-b pb-0.5 transition-colors disabled:opacity-40"
            style={{
              borderColor: engineMode === "kv" ? "var(--ink-primary)" : "transparent",
              color: engineMode === "kv" ? "var(--ink-primary)" : "var(--ink-muted)",
              fontWeight: engineMode === "kv" ? 500 : 400,
            }}
          >
            KV cache
          </button>
          <button
            type="button"
            disabled={isGenerating || !artifactSourceReady}
            onClick={() => void loadModel("stateless").catch(() => undefined)}
            className="border-b pb-0.5 transition-colors disabled:opacity-40"
            style={{
              borderColor: engineMode === "stateless" ? "var(--ink-primary)" : "transparent",
              color: engineMode === "stateless" ? "var(--ink-primary)" : "var(--ink-muted)",
              fontWeight: engineMode === "stateless" ? 500 : 400,
            }}
          >
            Stateless fallback
          </button>
        </div>
      </header>

      <div className="border-b pb-4" style={{ borderColor: "var(--border)" }}>
        <ModelStatusBanner />
      </div>

      <p
        className="border-l-2 pl-3 text-[13px]"
        style={{ borderColor: "var(--status-warn)", color: "var(--ink-secondary)" }}
      >
        Sampling controls are experimental. No sampling profile has been validated for factual
        accuracy. Greedy (T=0.0, rep=1.12) is the evaluation baseline.
      </p>

      <div className="grid gap-8 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <div className="space-y-2">
            <label htmlFor="pg-question" className="block text-[13px] font-medium">
              Question
            </label>
            <textarea
              id="pg-question"
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              className="w-full resize-y rounded-lg border bg-transparent px-3 py-2 text-[14px] outline-none focus:border-[var(--border-strong)]"
              style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-surface)" }}
            />
          </div>

          <div className="space-y-1.5">
            <div className="text-[12px]" style={{ color: "var(--ink-muted)" }}>
              Formatted prompt sent to model
            </div>
            <pre
              className="overflow-x-auto rounded-lg border px-3 py-2 font-mono text-[12px]"
              style={{
                borderColor: "var(--border)",
                backgroundColor: "var(--bg-surface)",
                color: "var(--ink-secondary)",
              }}
            >
              {formattedPrompt}
            </pre>
          </div>

          <div className="space-y-3 border-t pt-4 text-[13px]" style={{ borderColor: "var(--border)" }}>
            <div className="space-y-1">
              <div className="flex justify-between">
                <span>Max new tokens</span>
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-secondary)" }}>
                  {maxNewTokens}
                </span>
              </div>
              <input
                type="range"
                min={16}
                max={256}
                step={16}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                className="w-full accent-[var(--ink-primary)]"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between">
                <span>Temperature</span>
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-secondary)" }}>
                  {temperature.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1.2}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-[var(--ink-primary)]"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between">
                <span>Top-K (when T &gt; 0)</span>
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-secondary)" }}>
                  {temperature > 0 ? topK : "disabled"}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={100}
                step={1}
                disabled={temperature === 0}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-[var(--ink-primary)] disabled:opacity-35"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between">
                <span>Repetition penalty</span>
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-secondary)" }}>
                  {repetitionPenalty.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={1.0}
                max={1.5}
                step={0.02}
                value={repetitionPenalty}
                onChange={(e) => setRepetitionPenalty(Number(e.target.value))}
                className="w-full accent-[var(--ink-primary)]"
              />
            </div>

            <div className="flex items-center justify-between">
              <span>Penalty scope</span>
              <select
                value={penaltyScope}
                onChange={(e) => setPenaltyScope(e.target.value as "generated" | "all")}
                className="rounded-md border bg-transparent px-2 py-1 font-mono text-[12px]"
                style={{ borderColor: "var(--border)" }}
              >
                <option value="generated" style={{ backgroundColor: "var(--bg-elevated)" }}>
                  generated
                </option>
                <option value="all" style={{ backgroundColor: "var(--bg-elevated)" }}>
                  all
                </option>
              </select>
            </div>

            <div className="pt-2">
              {isGenerating ? (
                <button
                  type="button"
                  onClick={stopGeneration}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-md py-2 text-[13px] font-medium text-white"
                  style={{ backgroundColor: "var(--status-err)" }}
                >
                  <Square className="h-3.5 w-3.5 fill-current" /> Stop generation
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleRun()}
                  disabled={!question.trim()}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-md py-2 text-[13px] font-medium transition-colors hover:bg-[var(--btn-primary-hover)] disabled:opacity-35"
                  style={{
                    backgroundColor: "var(--btn-primary-bg)",
                    color: "var(--btn-primary-fg)",
                  }}
                >
                  <Play className="h-3.5 w-3.5 fill-current" /> Run prompt
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="space-y-6 lg:col-span-7">
          <div className="min-h-[260px] border-t pt-4 lg:border-t-0 lg:pt-0" style={{ borderColor: "var(--border)" }}>
            <div className="mb-3 flex items-center justify-between">
              <span className="text-[12px] font-medium" style={{ color: "var(--ink-secondary)" }}>
                Output{isGenerating ? ` · streaming (${streamTokens} tok)` : ""}
              </span>
              {displayOutput && (
                <button
                  type="button"
                  onClick={async () => {
                    await navigator.clipboard.writeText(displayOutput).catch(() => undefined);
                    setCopied(true);
                    setTimeout(() => setCopied(false), 1500);
                  }}
                  className="inline-flex items-center gap-1 text-[12px] transition-colors hover:text-[var(--ink-primary)]"
                  style={{ color: "var(--ink-muted)" }}
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? "Copied" : "Copy"}
                </button>
              )}
            </div>
            {error ? (
              <p role="alert" className="text-[13px]" style={{ color: "var(--status-err)" }}>
                {error}
              </p>
            ) : displayOutput ? (
              <SafeMarkdown content={displayOutput} />
            ) : (
              <p className="py-10 text-[14px]" style={{ color: "var(--ink-muted)" }}>
                Load the model and click Run prompt to inspect client-side output.
              </p>
            )}
          </div>

          <dl
            className="grid grid-cols-2 gap-x-6 gap-y-4 border-t pt-5 font-mono text-[12px] tabular-nums sm:grid-cols-3"
            style={{ borderColor: "var(--border)" }}
          >
            <div>
              <dt style={{ color: "var(--ink-muted)" }}>Engine</dt>
              <dd className="mt-0.5">{loadedMetrics?.provider ?? `${engineMode} (not loaded)`}</dd>
            </div>
            <div>
              <dt style={{ color: "var(--ink-muted)" }}>Stop reason</dt>
              <dd className="mt-0.5">{result?.stopReason ?? "—"}</dd>
            </div>
            <div>
              <dt style={{ color: "var(--ink-muted)" }}>Prompt / gen tok</dt>
              <dd className="mt-0.5">
                {result ? `${result.promptIds.length} / ${result.generatedIds.length}` : "—"}
              </dd>
            </div>
            <div>
              <dt style={{ color: "var(--ink-muted)" }}>Prefill / TTFT</dt>
              <dd className="mt-0.5">
                {result
                  ? `${result.prefillMs !== null ? `${Math.round(result.prefillMs)}ms` : "n/a"} / ${result.ttftMs !== null ? `${Math.round(result.ttftMs)}ms` : "—"}`
                  : "—"}
              </dd>
            </div>
            <div>
              <dt style={{ color: "var(--ink-muted)" }}>Latency</dt>
              <dd className="mt-0.5">{result ? `${(result.totalMs / 1000).toFixed(2)}s` : "—"}</dd>
            </div>
            <div>
              <dt style={{ color: "var(--ink-muted)" }}>Throughput</dt>
              <dd className="mt-0.5">
                {result?.tokensPerSec ? `${result.tokensPerSec.toFixed(2)} tok/s` : "—"}
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
}
