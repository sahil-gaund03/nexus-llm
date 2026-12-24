"use client";

import React, { useState } from "react";

import { useNexus } from "../providers/NexusProvider.tsx";

function fmtMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ModelStatusBanner({ compact = false }: { compact?: boolean }) {
  const {
    loadState,
    statusDetail,
    receivedBytes,
    totalBytes,
    loadedMetrics,
    loadError,
    artifactSourceReady,
    artifactConfigMessage,
    loadModel,
    cancelLoad,
    clearModelCache,
  } = useNexus();
  const [detailsOpen, setDetailsOpen] = useState(false);

  if (loadState === "READY" && compact) {
    return null;
  }

  if (loadState === "READY" && loadedMetrics) {
    return (
      <div
        className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[12px]"
        style={{ color: "var(--ink-secondary)" }}
        role="status"
        aria-live="polite"
      >
        <div className="flex items-center gap-2">
          <span
            className="inline-block h-1.5 w-1.5 rounded-full"
            style={{ backgroundColor: "var(--status-ok)" }}
          />
          <span className="tabular-nums">
            Model ready · {loadedMetrics.engineMode === "stateless" ? "Stateless" : "KV cache"} ·
            SHA-256 verified{loadedMetrics.modelCacheHit ? " (cached)" : ""} ·{" "}
            {Math.round(loadedMetrics.initMs)} ms
          </span>
        </div>
        <button
          type="button"
          onClick={() => void clearModelCache()}
          className="text-[12px] underline-offset-2 transition-colors hover:text-[var(--ink-primary)] hover:underline"
          style={{ color: "var(--ink-muted)" }}
        >
          Clear cache
        </button>
      </div>
    );
  }

  if (
    loadState === "CHECKING_DEVICE" ||
    loadState === "DOWNLOADING" ||
    loadState === "VERIFYING" ||
    loadState === "INITIALIZING"
  ) {
    const pct =
      loadState === "DOWNLOADING" && totalBytes && totalBytes > 0
        ? Math.min(100, Math.round((receivedBytes / totalBytes) * 100))
        : null;
    const label =
      loadState === "DOWNLOADING"
        ? "Loading model"
        : loadState === "VERIFYING"
          ? "Verifying model"
          : loadState === "INITIALIZING"
            ? "Initializing runtime"
            : "Checking device";
    return (
      <div className="space-y-2 text-[12px]" role="status" aria-live="polite">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2" style={{ color: "var(--ink-primary)" }}>
            <span
              className="inline-block h-1.5 w-1.5 rounded-full"
              style={{ backgroundColor: "var(--status-warn)" }}
            />
            <span className="font-medium">{label}</span>
            <span className="tabular-nums" style={{ color: "var(--ink-muted)" }}>
              {loadState === "DOWNLOADING" && receivedBytes > 0
                ? `${fmtMb(receivedBytes)}${totalBytes ? ` / ${fmtMb(totalBytes)} (${pct}%)` : ""}`
                : statusDetail}
            </span>
          </div>
          {(loadState === "DOWNLOADING" || loadState === "CHECKING_DEVICE") && (
            <button
              type="button"
              onClick={cancelLoad}
              className="transition-colors hover:text-[var(--ink-primary)] hover:underline"
              style={{ color: "var(--ink-secondary)" }}
            >
              Cancel
            </button>
          )}
        </div>
        {loadState === "DOWNLOADING" && (
          <div className="h-[2px] w-full overflow-hidden" style={{ backgroundColor: "var(--border)" }}>
            <div
              className="h-full transition-all"
              style={{
                width: pct !== null ? `${pct}%` : "35%",
                backgroundColor: "var(--ink-primary)",
              }}
            />
          </div>
        )}
      </div>
    );
  }

  if (loadState === "ERROR") {
    return (
      <div className="space-y-1.5 text-[12px]" role="alert">
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <div className="flex items-center gap-2">
            <span
              className="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ backgroundColor: "var(--status-err)" }}
            />
            <span style={{ color: "var(--ink-primary)" }}>Loading failed</span>
            <button
              type="button"
              onClick={() => setDetailsOpen((v) => !v)}
              className="underline underline-offset-2 transition-colors hover:text-[var(--ink-primary)]"
              style={{ color: "var(--ink-muted)" }}
            >
              {detailsOpen ? "Hide details" : "Details"}
            </button>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void clearModelCache()}
              className="transition-colors hover:text-[var(--ink-primary)]"
              style={{ color: "var(--ink-muted)" }}
            >
              Clear cache
            </button>
            {artifactSourceReady && (
              <button
                type="button"
                onClick={() => void loadModel().catch(() => undefined)}
                className="rounded-md border px-2.5 py-1 font-medium transition-colors hover:bg-[var(--bg-hover)]"
                style={{ borderColor: "var(--border-strong)", color: "var(--ink-primary)" }}
              >
                Retry
              </button>
            )}
          </div>
        </div>
        {detailsOpen && (
          <p className="pl-3.5 leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
            {loadError ?? statusDetail} No external LLM fallback is used; inference runs strictly
            client-side.
          </p>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-2 text-[13px]">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2" style={{ color: "var(--ink-secondary)" }}>
          <span
            className="inline-block h-1.5 w-1.5 rounded-full"
            style={{ backgroundColor: "var(--ink-muted)" }}
          />
          <span>{artifactSourceReady ? "Model not loaded" : "Model awaiting release"}</span>
          <button
            type="button"
            onClick={() => setDetailsOpen((v) => !v)}
            className="text-[12px] underline-offset-2 transition-colors hover:text-[var(--ink-primary)] hover:underline"
            style={{ color: "var(--ink-muted)" }}
          >
            {detailsOpen ? "Hide details" : "Details"}
          </button>
        </div>
        <button
          type="button"
          disabled={!artifactSourceReady}
          onClick={() => void loadModel().catch(() => undefined)}
          className="rounded-md px-3 py-1.5 text-[12px] font-medium transition-colors hover:bg-[var(--btn-primary-hover)] disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:bg-[var(--btn-primary-bg)]"
          style={{
            backgroundColor: "var(--btn-primary-bg)",
            color: "var(--btn-primary-fg)",
          }}
        >
          {artifactSourceReady ? "Load NEXUS" : "Awaiting release"}
        </button>
      </div>
      {detailsOpen && (
        <div
          className="border-l-2 pl-3 text-[12px] leading-relaxed"
          style={{ borderColor: "var(--border-strong)", color: "var(--ink-secondary)" }}
        >
          <p>
            No model files download automatically. Clicking Load NEXUS fetches the FP32 KV-cache
            ONNX artifact (~78.4 MiB) and tokenizer (~527 KiB), then checks pinned SHA-256 digests
            before initializing WASM.
          </p>
          {artifactConfigMessage ? (
            <p className="mt-1.5" style={{ color: "var(--status-warn)" }}>
              {artifactConfigMessage}
            </p>
          ) : null}
        </div>
      )}
    </div>
  );
}
