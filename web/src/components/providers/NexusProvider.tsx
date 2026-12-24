"use client";

import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";

import {
  getModelArtifact,
  NEXUS_GEN0_RELEASE_CONFIG,
  type EngineMode,
} from "../../config/releaseArtifacts.ts";
import type { LoadState, LoadStatusUpdate } from "../../inference/loader.ts";
import type { SamplingConfig } from "../../inference/sampler.ts";
import type { WorkerCommand, WorkerEvent } from "../../inference/worker.ts";

export interface LoadedMetrics {
  engineMode: EngineMode;
  modelBytes: number;
  modelSha256: string;
  modelCacheHit: boolean;
  modelDownloadMs: number;
  modelVerifyMs: number;
  tokenizerBytes: number;
  tokenizerSha256: string;
  tokenizerCacheHit: boolean;
  initMs: number;
  provider: "wasm-simd-1thread-kv" | "wasm-simd-1thread-stateless";
}

export interface GenerationResult {
  requestId: string;
  engineMode: EngineMode;
  stopReason: "eos" | "max_tokens" | "cancelled";
  promptIds: number[];
  generatedIds: number[];
  text: string;
  prefillMs: number | null;
  ttftMs: number | null;
  totalMs: number;
  tokensPerSec: number | null;
  stepLatenciesMs: number[];
}

export interface GenerationProgress {
  requestId: string;
  text: string;
  tokens: number;
  lastStepMs: number;
}

interface GenerateCallbacks {
  onToken?: (p: GenerationProgress) => void;
}

interface NexusContextValue {
  theme: "dark" | "light";
  toggleTheme: () => void;
  loadState: LoadState;
  statusDetail: string;
  receivedBytes: number;
  totalBytes: number | null;
  loadedMetrics: LoadedMetrics | null;
  engineMode: EngineMode;
  setEngineMode: (mode: EngineMode) => void;
  artifactSourceReady: boolean;
  artifactConfigMessage: string | null;
  loadError: string | null;
  isGenerating: boolean;
  activeRequestId: string | null;
  loadModel: (overrideMode?: EngineMode) => Promise<void>;
  cancelLoad: () => void;
  clearModelCache: () => Promise<void>;
  generateSingleTurn: (
    question: string,
    maxNewTokens: number,
    sampling: SamplingConfig,
    callbacks?: GenerateCallbacks,
  ) => Promise<GenerationResult>;
  stopGeneration: () => void;
}

const NexusContext = createContext<NexusContextValue | null>(null);

const HF_REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const HF_SHA_RE = /^[0-9a-f]{40}$/i;

function resolveTrustedArtifactUrls(mode: EngineMode): {
  modelUrl: string | null;
  tokenizerUrl: string | null;
  message: string | null;
} {
  // Compile-time base for local verification only (never arbitrary user-supplied URLs).
  const localBase = process.env.NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE?.replace(/\/+$/, "") ?? "";
  const modelEntry = getModelArtifact(mode);
  if (localBase) {
    return {
      modelUrl: `${localBase}/${modelEntry.filename}`,
      tokenizerUrl: `${localBase}/${NEXUS_GEN0_RELEASE_CONFIG.tokenizer.filename}`,
      message: null,
    };
  }

  // Production Hugging Face Hub config: requires immutable 40-char commit SHA (never `main`).
  const hfRepo = process.env.NEXT_PUBLIC_NEXUS_HF_REPO?.trim() ?? "";
  const hfRevision = process.env.NEXT_PUBLIC_NEXUS_HF_REVISION?.trim() ?? "";
  if (hfRepo && hfRevision) {
    if (!HF_REPO_RE.test(hfRepo) || !HF_SHA_RE.test(hfRevision)) {
      return {
        modelUrl: null,
        tokenizerUrl: null,
        message:
          "Invalid Hugging Face artifact configuration: NEXT_PUBLIC_NEXUS_HF_REPO must be owner/repo and NEXT_PUBLIC_NEXUS_HF_REVISION must be a 40-character commit SHA.",
      };
    }
    const base = `https://huggingface.co/${hfRepo}/resolve/${hfRevision.toLowerCase()}`;
    return {
      modelUrl: `${base}/${modelEntry.filename}`,
      tokenizerUrl: `${base}/${NEXUS_GEN0_RELEASE_CONFIG.tokenizer.filename}`,
      message: null,
    };
  }

  return {
    modelUrl: null,
    tokenizerUrl: null,
    message:
      "Model artifacts are not yet published (awaiting release authorization and pinned Hugging Face 40-char commit SHA). No external LLM API or fallback model is used.",
  };
}

export function NexusProvider({ children }: { children: React.ReactNode }) {
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [loadState, setLoadState] = useState<LoadState>("NOT_LOADED");
  const [statusDetail, setStatusDetail] = useState<string>("Model not loaded");
  const [receivedBytes, setReceivedBytes] = useState<number>(0);
  const [totalBytes, setTotalBytes] = useState<number | null>(null);
  const [loadedMetrics, setLoadedMetrics] = useState<LoadedMetrics | null>(null);
  const [engineMode, setEngineMode] = useState<EngineMode>(
    NEXUS_GEN0_RELEASE_CONFIG.defaultEngineMode,
  );
  const [loadError, setLoadError] = useState<string | null>(null);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const pendingLoadRef = useRef<{ resolve: () => void; reject: (err: Error) => void } | null>(null);
  const pendingGenRef = useRef<{
    requestId: string;
    onToken?: (p: GenerationProgress) => void;
    resolve: (res: GenerationResult) => void;
    reject: (err: Error) => void;
  } | null>(null);

  useEffect(() => {
    const saved = typeof window !== "undefined" ? window.localStorage.getItem("nexus_theme") : null;
    if (saved === "light" || saved === "dark") {
      setTheme(saved);
      document.documentElement.dataset.theme = saved;
    } else {
      document.documentElement.dataset.theme = "dark";
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next = prev === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      window.localStorage.setItem("nexus_theme", next);
      return next;
    });
  }, []);

  // Ensure worker is instantiated lazily only when explicitly requested (zero preload!).
  const ensureWorker = useCallback((): Worker => {
    if (workerRef.current) return workerRef.current;
    const worker = new Worker("/worker.js", { type: "module" });
    worker.onmessage = (ev: MessageEvent<WorkerEvent>) => {
      const data = ev.data;
      if (data.type === "status") {
        const u: LoadStatusUpdate = data.update;
        setLoadState(u.state);
        setStatusDetail(u.detail);
        if (typeof u.receivedBytes === "number") setReceivedBytes(u.receivedBytes);
        if (u.totalBytes !== undefined) setTotalBytes(u.totalBytes);
      } else if (data.type === "loaded") {
        setLoadedMetrics(data.metrics);
        setLoadError(null);
        setLoadState("READY");
        setStatusDetail(`Ready · ${data.metrics.provider}`);
        pendingLoadRef.current?.resolve();
        pendingLoadRef.current = null;
      } else if (data.type === "loadError") {
        setLoadError(data.aborted ? null : data.message);
        setLoadState(data.aborted ? "NOT_LOADED" : "ERROR");
        setStatusDetail(data.aborted ? "Load cancelled" : data.message);
        pendingLoadRef.current?.reject(new Error(data.message));
        pendingLoadRef.current = null;
      } else if (data.type === "token") {
        const cur = pendingGenRef.current;
        if (cur && cur.requestId === data.requestId) {
          cur.onToken?.({
            requestId: data.requestId,
            text: data.text,
            tokens: data.step + 1,
            lastStepMs: data.stepMs,
          });
        }
      } else if (data.type === "done") {
        const cur = pendingGenRef.current;
        if (cur && cur.requestId === data.requestId) {
          pendingGenRef.current = null;
          setActiveRequestId(null);
          cur.resolve({
            requestId: data.requestId,
            engineMode: data.engineMode,
            stopReason: data.stopReason,
            promptIds: data.promptIds,
            generatedIds: data.generatedIds,
            text: data.text,
            prefillMs: data.prefillMs,
            ttftMs: data.ttftMs,
            totalMs: data.totalMs,
            tokensPerSec: data.tokensPerSec,
            stepLatenciesMs: data.stepLatenciesMs,
          });
        }
      } else if (data.type === "generateError") {
        const cur = pendingGenRef.current;
        if (cur && cur.requestId === data.requestId) {
          pendingGenRef.current = null;
          setActiveRequestId(null);
          cur.reject(new Error(data.message));
        }
      }
    };
    worker.onerror = (err) => {
      const msg = err.message || "Worker runtime error";
      setLoadState("ERROR");
      setLoadError(msg);
      setStatusDetail(msg);
      pendingLoadRef.current?.reject(new Error(msg));
      pendingLoadRef.current = null;
      if (pendingGenRef.current) {
        const g = pendingGenRef.current;
        pendingGenRef.current = null;
        setActiveRequestId(null);
        g.reject(new Error(msg));
      }
    };
    workerRef.current = worker;
    return worker;
  }, []);

  useEffect(() => {
    return () => {
      if (workerRef.current) {
        workerRef.current.postMessage({ type: "dispose" } satisfies WorkerCommand);
        workerRef.current.terminate();
        workerRef.current = null;
      }
    };
  }, []);

  const urls = resolveTrustedArtifactUrls(engineMode);

  const loadModel = useCallback(
    async (overrideMode?: EngineMode) => {
      const targetMode = overrideMode ?? engineMode;
      const target = resolveTrustedArtifactUrls(targetMode);
      if (!target.modelUrl || !target.tokenizerUrl) {
        const msg = target.message ?? "Artifact source not configured.";
        setLoadState("ERROR");
        setLoadError(msg);
        setStatusDetail(msg);
        return;
      }
      if (pendingLoadRef.current) return;
      setEngineMode(targetMode);
      setLoadError(null);
      setReceivedBytes(0);
      setTotalBytes(null);
      const worker = ensureWorker();
      const modelUrl = target.modelUrl;
      const tokenizerUrl = target.tokenizerUrl;
      return new Promise<void>((resolve, reject) => {
        pendingLoadRef.current = { resolve, reject };
        worker.postMessage({
          type: "load",
          modelUrl,
          tokenizerUrl,
          wasmPaths: "/ort/",
          engineMode: targetMode,
        } satisfies WorkerCommand);
      });
    },
    [engineMode, ensureWorker],
  );

  const cancelLoad = useCallback(() => {
    workerRef.current?.postMessage({ type: "cancelLoad" } satisfies WorkerCommand);
  }, []);

  const clearModelCache = useCallback(async () => {
    if (workerRef.current) {
      workerRef.current.postMessage({ type: "clearCache" } satisfies WorkerCommand);
    } else if (typeof caches !== "undefined") {
      await caches.delete(NEXUS_GEN0_RELEASE_CONFIG.releaseId).catch(() => undefined);
    }
    if (loadState === "READY") {
      // Keep active in-memory session metrics aligned with header status; only mark cache evicted.
      setLoadedMetrics((prev) =>
        prev ? { ...prev, modelCacheHit: false, tokenizerCacheHit: false } : prev,
      );
      setStatusDetail("Ready · disk cache cleared (still loaded in memory)");
    } else {
      setLoadedMetrics(null);
      setLoadState("NOT_LOADED");
      setStatusDetail("Cached artifacts cleared");
    }
  }, [loadState]);

  const generateSingleTurn = useCallback(
    (
      question: string,
      maxNewTokens: number,
      sampling: SamplingConfig,
      callbacks?: GenerateCallbacks,
    ): Promise<GenerationResult> => {
      if (loadState !== "READY" || !workerRef.current) {
        return Promise.reject(new Error("Model is not loaded."));
      }
      if (pendingGenRef.current) {
        return Promise.reject(new Error("Generation already in progress."));
      }
      const requestId = `req_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      setActiveRequestId(requestId);
      return new Promise<GenerationResult>((resolve, reject) => {
        pendingGenRef.current = { requestId, onToken: callbacks?.onToken, resolve, reject };
        workerRef.current!.postMessage({
          type: "generate",
          requestId,
          question,
          maxNewTokens,
          sampling,
        } satisfies WorkerCommand);
      });
    },
    [loadState],
  );

  const stopGeneration = useCallback(() => {
    if (activeRequestId && workerRef.current) {
      workerRef.current.postMessage({
        type: "cancelGenerate",
        requestId: activeRequestId,
      } satisfies WorkerCommand);
    }
  }, [activeRequestId]);

  return (
    <NexusContext.Provider
      value={{
        theme,
        toggleTheme,
        loadState,
        statusDetail,
        receivedBytes,
        totalBytes,
        loadedMetrics,
        engineMode,
        setEngineMode,
        artifactSourceReady: Boolean(urls.modelUrl && urls.tokenizerUrl),
        artifactConfigMessage: urls.message,
        loadError,
        isGenerating: activeRequestId !== null,
        activeRequestId,
        loadModel,
        cancelLoad,
        clearModelCache,
        generateSingleTurn,
        stopGeneration,
      }}
    >
      {children}
    </NexusContext.Provider>
  );
}

export function useNexus(): NexusContextValue {
  const ctx = useContext(NexusContext);
  if (!ctx) throw new Error("useNexus must be used inside NexusProvider");
  return ctx;
}
