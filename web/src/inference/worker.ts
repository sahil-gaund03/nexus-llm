/**
 * Canonical NEXUS Gen-0 Web Worker (Phase 2C).
 * - Default mode: `"kv"` (`model_kv_fp32_exp.onnx`, single-threaded SIMD WASM).
 * - Reference/fallback mode: `"stateless"` (`model_fp32.onnx`, single-threaded SIMD WASM).
 * Reuses `loader.ts` for Cache API persistence, WebCrypto SHA-256 verification before ORT init,
 * abort handling, and single-flight loading/generation mutexes. Disposes all ONNX tensors on
 * success, error, and cancellation paths.
 */

import * as ort from "onnxruntime-web/wasm";

import {
  getModelArtifact,
  NEXUS_GEN0_RELEASE_CONFIG,
  type EngineMode,
  type ModelArtifactEntry,
} from "../config/releaseArtifacts.ts";
import { clearArtifactCache, loadAndVerifyArtifact, type LoadStatusUpdate } from "./loader.ts";
import { prepareSingleTurnPrompt } from "./prompt.ts";
import { selectNextToken, type SamplingConfig } from "./sampler.ts";
import { NexusByteLevelTokenizer } from "./tokenizer.ts";

export type WorkerCommand =
  | {
      type: "load";
      modelUrl: string;
      tokenizerUrl: string;
      wasmPaths: string;
      engineMode?: EngineMode;
      cacheName?: string;
    }
  | { type: "cancelLoad" }
  | {
      type: "generate";
      requestId: string;
      question: string;
      maxNewTokens: number;
      sampling: SamplingConfig;
    }
  | {
      type: "generateRawIds";
      requestId: string;
      promptIds: number[];
      maxNewTokens: number;
      sampling: SamplingConfig;
    }
  | { type: "cancelGenerate"; requestId: string }
  | { type: "clearCache"; cacheName?: string }
  | { type: "dispose" };

export type WorkerEvent =
  | { type: "status"; update: LoadStatusUpdate }
  | {
      type: "loaded";
      metrics: {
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
      };
    }
  | { type: "loadError"; message: string; aborted: boolean }
  | {
      type: "token";
      requestId: string;
      tokenId: number;
      step: number;
      text: string;
      stepMs: number;
    }
  | {
      type: "done";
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
  | { type: "generateError"; requestId: string; message: string }
  | { type: "cacheCleared" };

let session: ort.InferenceSession | null = null;
let loadedModelMeta: ModelArtifactEntry | null = null;
let loadedMode: EngineMode = NEXUS_GEN0_RELEASE_CONFIG.defaultEngineMode;
let tokenizer: NexusByteLevelTokenizer | null = null;
let loadAbort: AbortController | null = null;
let isLoading = false;
let activeGenId: string | null = null;
let genCancelled = false;

function post(event: WorkerEvent): void {
  self.postMessage(event);
}

function disposeTensorMap(tensors: Record<string, ort.Tensor>): void {
  for (const t of Object.values(tensors)) {
    try {
      t.dispose();
    } catch {
      // Ignore already-disposed tensors during unwind.
    }
  }
}

function makeEmptyPast(meta: ModelArtifactEntry): Record<string, ort.Tensor> {
  const past: Record<string, ort.Tensor> = {};
  for (let i = 0; i < meta.nLayers; i++) {
    past[`past_key_${i}`] = new ort.Tensor("float32", new Float32Array(0), [
      1,
      meta.nHeads,
      0,
      meta.headDim,
    ]);
    past[`past_value_${i}`] = new ort.Tensor("float32", new Float32Array(0), [
      1,
      meta.nHeads,
      0,
      meta.headDim,
    ]);
  }
  return past;
}

async function handleLoad(cmd: Extract<WorkerCommand, { type: "load" }>): Promise<void> {
  if (isLoading) {
    post({ type: "loadError", message: "Model load already in progress.", aborted: false });
    return;
  }
  if (activeGenId !== null) {
    post({
      type: "loadError",
      message: "Cannot reload model while generation is active.",
      aborted: false,
    });
    return;
  }

  isLoading = true;
  loadAbort = new AbortController();
  const signal = loadAbort.signal;
  const mode: EngineMode = cmd.engineMode ?? NEXUS_GEN0_RELEASE_CONFIG.defaultEngineMode;
  const modelEntry = getModelArtifact(mode);
  const cacheName = cmd.cacheName ?? NEXUS_GEN0_RELEASE_CONFIG.releaseId;

  try {
    post({
      type: "status",
      update: { state: "CHECKING_DEVICE", detail: "Checking WebAssembly and WebCrypto support..." },
    });
    if (typeof WebAssembly === "undefined" || typeof crypto?.subtle === "undefined") {
      throw new Error("Browser lacks required WebAssembly or WebCrypto SHA-256 support.");
    }

    const tokArt = await loadAndVerifyArtifact({
      url: cmd.tokenizerUrl,
      entry: NEXUS_GEN0_RELEASE_CONFIG.tokenizer,
      cacheName,
      signal,
      onStatus: (update) => post({ type: "status", update }),
    });

    const modelArt = await loadAndVerifyArtifact({
      url: cmd.modelUrl,
      entry: modelEntry,
      cacheName,
      signal,
      onStatus: (update) => post({ type: "status", update }),
    });

    if (signal.aborted) {
      throw new DOMException("Load aborted before ONNX init", "AbortError");
    }

    const provider =
      mode === "kv" ? "wasm-simd-1thread-kv" : "wasm-simd-1thread-stateless";
    post({
      type: "status",
      update: { state: "INITIALIZING", detail: `Initializing ${provider} session...` },
    });
    const initStart = performance.now();

    if (session) {
      await session.release();
      session = null;
      loadedModelMeta = null;
    }

    // Strict single-threaded SIMD WASM baseline (no COOP/COEP SharedArrayBuffer required).
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = cmd.wasmPaths;

    const nextTokenizer = NexusByteLevelTokenizer.fromJsonText(
      new TextDecoder("utf-8").decode(tokArt.bytes),
    );
    const nextSession = await ort.InferenceSession.create(modelArt.bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    tokenizer = nextTokenizer;
    session = nextSession;
    loadedModelMeta = modelEntry;
    loadedMode = mode;
    const initMs = performance.now() - initStart;

    post({
      type: "status",
      update: { state: "READY", detail: `Ready · ${provider}`, elapsedMs: initMs },
    });
    post({
      type: "loaded",
      metrics: {
        engineMode: mode,
        modelBytes: modelArt.bytes.byteLength,
        modelSha256: modelArt.sha256,
        modelCacheHit: modelArt.cacheHit,
        modelDownloadMs: modelArt.downloadMs,
        modelVerifyMs: modelArt.verifyMs,
        tokenizerBytes: tokArt.bytes.byteLength,
        tokenizerSha256: tokArt.sha256,
        tokenizerCacheHit: tokArt.cacheHit,
        initMs,
        provider,
      },
    });
  } catch (err) {
    const aborted = err instanceof DOMException && err.name === "AbortError";
    const msg = err instanceof Error ? err.message : String(err);
    post({
      type: "status",
      update: {
        state: aborted ? "NOT_LOADED" : "ERROR",
        detail: aborted ? "Load cancelled." : msg,
      },
    });
    post({ type: "loadError", message: msg, aborted });
  } finally {
    isLoading = false;
    loadAbort = null;
  }
}

async function runKvGeneration(
  requestId: string,
  promptIds: number[],
  maxNewTokens: number,
  sampling: SamplingConfig,
  activeSession: ort.InferenceSession,
  activeTok: NexusByteLevelTokenizer,
  meta: ModelArtifactEntry,
): Promise<void> {
  const { contextLength, eosTokenId, vocabSize } = NEXUS_GEN0_RELEASE_CONFIG;
  const generatedIds: number[] = [];
  const stepLatenciesMs: number[] = [];
  let prefillMs = 0;
  let ttftMs: number | null = null;
  let stopReason: "eos" | "max_tokens" | "cancelled" = "max_tokens";
  const startTime = performance.now();

  // Fresh isolated KV state per independent request (never shared across sessions/turns).
  let pastTensors = makeEmptyPast(meta);
  try {
    const pLen = promptIds.length;
    const pIdsTensor = new ort.Tensor(
      "int64",
      BigInt64Array.from(promptIds, (x) => BigInt(x)),
      [1, pLen],
    );
    const pPosTensor = new ort.Tensor(
      "int64",
      BigInt64Array.from({ length: pLen }, (_, i) => BigInt(i)),
      [1, pLen],
    );

    let prefillOut: ort.InferenceSession.OnnxValueMapType | null = null;
    let lastLogitsCopy: Float32Array;
    const pfStart = performance.now();
    try {
      prefillOut = await activeSession.run({
        input_ids: pIdsTensor,
        position_ids: pPosTensor,
        ...pastTensors,
      });
      const logitsTensor = prefillOut.logits;
      const allLogits = logitsTensor.data as Float32Array;
      const lastOff = (pLen - 1) * vocabSize;
      lastLogitsCopy = new Float32Array(allLogits.subarray(lastOff, lastOff + vocabSize));
      logitsTensor.dispose();

      const nextPast: Record<string, ort.Tensor> = {};
      for (let i = 0; i < meta.nLayers; i++) {
        nextPast[`past_key_${i}`] = prefillOut[`present_key_${i}`];
        nextPast[`past_value_${i}`] = prefillOut[`present_value_${i}`];
      }
      disposeTensorMap(pastTensors);
      pastTensors = nextPast;
    } catch (err) {
      if (prefillOut) {
        disposeTensorMap(prefillOut);
      }
      throw err;
    } finally {
      pIdsTensor.dispose();
      pPosTensor.dispose();
    }
    prefillMs = performance.now() - pfStart;

    for (let step = 0; step < maxNewTokens; step++) {
      if (step > 0) {
        // Yield macrotask so queued `cancelGenerate` messages execute before next ONNX op.
        await new Promise<void>((resolve) => setTimeout(resolve, 0));
      }
      if (genCancelled) {
        stopReason = "cancelled";
        break;
      }

      const seenIds =
        sampling.penaltyScope === "generated"
          ? generatedIds.slice(-contextLength)
          : [...promptIds, ...generatedIds].slice(-contextLength);
      const nextTok = selectNextToken(lastLogitsCopy, seenIds, sampling);
      if (ttftMs === null) {
        ttftMs = performance.now() - startTime;
      }

      generatedIds.push(nextTok);
      post({
        type: "token",
        requestId,
        tokenId: nextTok,
        step,
        text: activeTok.decode(generatedIds, true),
        stepMs: step === 0 ? prefillMs : (stepLatenciesMs[stepLatenciesMs.length - 1] ?? 0),
      });

      if (nextTok === eosTokenId) {
        stopReason = "eos";
        break;
      }
      if (step + 1 >= maxNewTokens) {
        break;
      }

      const absPos = pLen + step;
      const dIdsTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(nextTok)]), [1, 1]);
      const dPosTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(absPos)]), [1, 1]);
      const ds = performance.now();
      let decOut: ort.InferenceSession.OnnxValueMapType | null = null;
      try {
        decOut = await activeSession.run({
          input_ids: dIdsTensor,
          position_ids: dPosTensor,
          ...pastTensors,
        });
        const logitsTensor = decOut.logits;
        lastLogitsCopy = new Float32Array(logitsTensor.data as Float32Array);
        logitsTensor.dispose();

        const nextPast: Record<string, ort.Tensor> = {};
        for (let i = 0; i < meta.nLayers; i++) {
          nextPast[`past_key_${i}`] = decOut[`present_key_${i}`];
          nextPast[`past_value_${i}`] = decOut[`present_value_${i}`];
        }
        disposeTensorMap(pastTensors);
        pastTensors = nextPast;
      } catch (err) {
        if (decOut) {
          disposeTensorMap(decOut);
        }
        throw err;
      } finally {
        dIdsTensor.dispose();
        dPosTensor.dispose();
      }
      stepLatenciesMs.push(performance.now() - ds);
    }

    const totalMs = performance.now() - startTime;
    post({
      type: "done",
      requestId,
      engineMode: "kv",
      stopReason,
      promptIds,
      generatedIds,
      text: activeTok.decode(generatedIds, true),
      prefillMs,
      ttftMs,
      totalMs,
      tokensPerSec: totalMs > 0 ? (generatedIds.length / totalMs) * 1000 : null,
      stepLatenciesMs,
    });
  } finally {
    disposeTensorMap(pastTensors);
  }
}

async function runStatelessGeneration(
  requestId: string,
  promptIds: number[],
  maxNewTokens: number,
  sampling: SamplingConfig,
  activeSession: ort.InferenceSession,
  activeTok: NexusByteLevelTokenizer,
): Promise<void> {
  const { contextLength, eosTokenId, vocabSize } = NEXUS_GEN0_RELEASE_CONFIG;
  const ids = [...promptIds];
  const generatedIds: number[] = [];
  const stepLatenciesMs: number[] = [];
  const startTime = performance.now();
  let ttftMs: number | null = null;
  let stopReason: "eos" | "max_tokens" | "cancelled" = "max_tokens";

  for (let step = 0; step < maxNewTokens; step++) {
    if (step > 0) {
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
    if (genCancelled) {
      stopReason = "cancelled";
      break;
    }

    const windowStart = Math.max(0, ids.length - contextLength);
    const windowLen = ids.length - windowStart;
    const inputData = new BigInt64Array(windowLen);
    for (let i = 0; i < windowLen; i++) {
      inputData[i] = BigInt(ids[windowStart + i]);
    }

    const stepStart = performance.now();
    const inputTensor = new ort.Tensor("int64", inputData, [1, windowLen]);
    let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
    let nextTokenId: number = eosTokenId;
    try {
      outputs = await activeSession.run({ input_ids: inputTensor });
      const logitsTensor = outputs.logits;
      const allLogits = logitsTensor.data as Float32Array;
      const lastOffset = (windowLen - 1) * vocabSize;
      const lastLogits = allLogits.subarray(lastOffset, lastOffset + vocabSize);
      const seenIds =
        sampling.penaltyScope === "generated"
          ? generatedIds.slice(-contextLength)
          : ids.slice(-contextLength);
      nextTokenId = selectNextToken(lastLogits, seenIds, sampling);
    } finally {
      inputTensor.dispose();
      if (outputs) {
        disposeTensorMap(outputs);
      }
    }

    const stepMs = performance.now() - stepStart;
    stepLatenciesMs.push(stepMs);
    if (ttftMs === null) {
      ttftMs = performance.now() - startTime;
    }
    generatedIds.push(nextTokenId);
    ids.push(nextTokenId);
    post({
      type: "token",
      requestId,
      tokenId: nextTokenId,
      step,
      text: activeTok.decode(generatedIds, true),
      stepMs,
    });
    if (nextTokenId === eosTokenId) {
      stopReason = "eos";
      break;
    }
  }

  const totalMs = performance.now() - startTime;
  post({
    type: "done",
    requestId,
    engineMode: "stateless",
    stopReason,
    promptIds,
    generatedIds,
    text: activeTok.decode(generatedIds, true),
    prefillMs: null,
    ttftMs,
    totalMs,
    tokensPerSec: totalMs > 0 ? (generatedIds.length / totalMs) * 1000 : null,
    stepLatenciesMs,
  });
}

async function handleGenerate(
  requestId: string,
  promptIds: number[],
  maxNewTokens: number,
  sampling: SamplingConfig,
): Promise<void> {
  if (!session || !tokenizer || !loadedModelMeta) {
    post({ type: "generateError", requestId, message: "Model is not loaded." });
    return;
  }
  if (isLoading) {
    post({ type: "generateError", requestId, message: "Model is currently reloading." });
    return;
  }
  if (activeGenId !== null) {
    post({
      type: "generateError",
      requestId,
      message: "Another generation is already running.",
    });
    return;
  }
  const { contextLength } = NEXUS_GEN0_RELEASE_CONFIG;
  if (promptIds.length === 0 || promptIds.length + maxNewTokens > contextLength) {
    post({
      type: "generateError",
      requestId,
      message: `Prompt (${promptIds.length} tok) + maxNewTokens (${maxNewTokens}) exceeds ${contextLength}.`,
    });
    return;
  }

  activeGenId = requestId;
  genCancelled = false;
  try {
    if (loadedMode === "kv") {
      await runKvGeneration(requestId, promptIds, maxNewTokens, sampling, session, tokenizer, loadedModelMeta);
    } else {
      await runStatelessGeneration(requestId, promptIds, maxNewTokens, sampling, session, tokenizer);
    }
  } catch (err) {
    post({
      type: "generateError",
      requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    activeGenId = null;
    genCancelled = false;
  }
}

self.onmessage = async (ev: MessageEvent<WorkerCommand>): Promise<void> => {
  const cmd = ev.data;
  if (cmd.type === "load") {
    await handleLoad(cmd);
  } else if (cmd.type === "cancelLoad") {
    loadAbort?.abort();
  } else if (cmd.type === "generate") {
    if (!tokenizer) {
      post({ type: "generateError", requestId: cmd.requestId, message: "Model is not loaded." });
      return;
    }
    const prompt = prepareSingleTurnPrompt(
      tokenizer,
      cmd.question,
      cmd.maxNewTokens,
      NEXUS_GEN0_RELEASE_CONFIG.contextLength,
    );
    if (!prompt.ok) {
      post({
        type: "generateError",
        requestId: cmd.requestId,
        message: prompt.error ?? "Invalid prompt.",
      });
      return;
    }
    await handleGenerate(cmd.requestId, prompt.promptIds, cmd.maxNewTokens, cmd.sampling);
  } else if (cmd.type === "generateRawIds") {
    await handleGenerate(cmd.requestId, cmd.promptIds, cmd.maxNewTokens, cmd.sampling);
  } else if (cmd.type === "cancelGenerate") {
    if (activeGenId === cmd.requestId) {
      genCancelled = true;
    }
  } else if (cmd.type === "clearCache") {
    await clearArtifactCache(cmd.cacheName ?? NEXUS_GEN0_RELEASE_CONFIG.releaseId);
    post({ type: "cacheCleared" });
  } else if (cmd.type === "dispose") {
    loadAbort?.abort();
    genCancelled = true;
    if (session) {
      await session.release();
      session = null;
      loadedModelMeta = null;
    }
    tokenizer = null;
  }
};
