/**
 * Isolated experimental KV-cache Web Worker (Phase 2B spike).
 * Does NOT replace or modify `web/src/inference/worker.ts` (stateless baseline).
 * Uses `wasm-simd-1thread` with fresh per-request KV tensors and strict disposal.
 */

import * as ort from "onnxruntime-web/wasm";

import { sha256Hex } from "./loader.ts";
import { prepareSingleTurnPrompt } from "./prompt.ts";
import { selectNextToken, type SamplingConfig } from "./sampler.ts";
import { NexusByteLevelTokenizer } from "./tokenizer.ts";

const N_LAYERS = 8;
const N_HEADS = 6;
const HEAD_DIM = 64;
const CONTEXT_LENGTH = 512;
const VOCAB_SIZE = 8000;
const EOS_TOKEN_ID = 3;

export type KvWorkerCommand =
  | {
      type: "load";
      modelUrl: string;
      expectedModelSha256: string;
      tokenizerUrl: string;
      expectedTokenizerSha256: string;
      wasmPaths: string;
    }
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
  | { type: "dispose" };

let session: ort.InferenceSession | null = null;
let tokenizer: NexusByteLevelTokenizer | null = null;
let activeGenId: string | null = null;
let genCancelled = false;

function disposeMap(tensors: Record<string, ort.Tensor>): void {
  for (const t of Object.values(tensors)) {
    try {
      t.dispose();
    } catch {
      // Ignore already-disposed tensors during unwind.
    }
  }
}

function makeEmptyPast(): Record<string, ort.Tensor> {
  const past: Record<string, ort.Tensor> = {};
  for (let i = 0; i < N_LAYERS; i++) {
    past[`past_key_${i}`] = new ort.Tensor("float32", new Float32Array(0), [1, N_HEADS, 0, HEAD_DIM]);
    past[`past_value_${i}`] = new ort.Tensor("float32", new Float32Array(0), [1, N_HEADS, 0, HEAD_DIM]);
  }
  return past;
}

async function handleLoad(cmd: Extract<KvWorkerCommand, { type: "load" }>): Promise<void> {
  try {
    const t0 = performance.now();
    const [tokRes, modelRes] = await Promise.all([
      fetch(cmd.tokenizerUrl, { cache: "no-store" }),
      fetch(cmd.modelUrl, { cache: "no-store" }),
    ]);
    if (!tokRes.ok) throw new Error(`HTTP ${tokRes.status} tokenizer`);
    if (!modelRes.ok) throw new Error(`HTTP ${modelRes.status} model`);
    const tokBytes = new Uint8Array(await tokRes.arrayBuffer());
    const modelBytes = new Uint8Array(await modelRes.arrayBuffer());
    const dlMs = performance.now() - t0;

    const tv0 = performance.now();
    const tokSha = await sha256Hex(tokBytes);
    const modelSha = await sha256Hex(modelBytes);
    const verifyMs = performance.now() - tv0;

    if (tokSha !== cmd.expectedTokenizerSha256.toLowerCase()) {
      throw new Error(`Tokenizer SHA-256 mismatch: ${tokSha}`);
    }
    if (modelSha !== cmd.expectedModelSha256.toLowerCase()) {
      throw new Error(`KV model SHA-256 mismatch: ${modelSha}`);
    }

    const ti0 = performance.now();
    if (session) {
      await session.release();
      session = null;
    }
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = cmd.wasmPaths;

    tokenizer = NexusByteLevelTokenizer.fromJsonText(new TextDecoder("utf-8").decode(tokBytes));
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const initMs = performance.now() - ti0;

    self.postMessage({
      type: "loaded",
      metrics: {
        modelBytes: modelBytes.byteLength,
        modelSha256: modelSha,
        tokenizerSha256: tokSha,
        downloadMs: dlMs,
        verifyMs,
        initMs,
        provider: "wasm-simd-1thread-kv-exp",
      },
    });
  } catch (err) {
    self.postMessage({
      type: "loadError",
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

async function runGeneration(
  requestId: string,
  promptIds: number[],
  maxNewTokens: number,
  sampling: SamplingConfig,
): Promise<void> {
  if (!session || !tokenizer) {
    self.postMessage({ type: "generateError", requestId, message: "Model not loaded." });
    return;
  }
  if (activeGenId !== null) {
    self.postMessage({ type: "generateError", requestId, message: "Generation already active." });
    return;
  }
  if (promptIds.length === 0 || promptIds.length + maxNewTokens > CONTEXT_LENGTH) {
    self.postMessage({
      type: "generateError",
      requestId,
      message: `Prompt len (${promptIds.length}) + maxNewTokens (${maxNewTokens}) exceeds ${CONTEXT_LENGTH}.`,
    });
    return;
  }

  activeGenId = requestId;
  genCancelled = false;
  const generatedIds: number[] = [];
  const stepLatenciesMs: number[] = [];
  let prefillMs = 0;
  let ttftMs: number | null = null;
  let stopReason: "eos" | "max_tokens" | "cancelled" = "max_tokens";
  const startTime = performance.now();

  // Fresh isolated KV state per independent request (zero cross-conversation reuse).
  let pastTensors = makeEmptyPast();

  try {
    // 1. Prefill: run full prompt [0 .. P-1] with empty past [1, 6, 0, 64].
    const pLen = promptIds.length;
    const pIdsData = BigInt64Array.from(promptIds, (x) => BigInt(x));
    const pPosData = BigInt64Array.from({ length: pLen }, (_, i) => BigInt(i));
    const pIdsTensor = new ort.Tensor("int64", pIdsData, [1, pLen]);
    const pPosTensor = new ort.Tensor("int64", pPosData, [1, pLen]);

    let prefillOut: ort.InferenceSession.OnnxValueMapType | null = null;
    let lastLogitsCopy: Float32Array;
    const pfStart = performance.now();
    try {
      prefillOut = await session.run({
        input_ids: pIdsTensor,
        position_ids: pPosTensor,
        ...pastTensors,
      });
      const logitsTensor = prefillOut.logits;
      const allLogits = logitsTensor.data as Float32Array;
      const lastOff = (pLen - 1) * VOCAB_SIZE;
      lastLogitsCopy = new Float32Array(allLogits.subarray(lastOff, lastOff + VOCAB_SIZE));
      logitsTensor.dispose();

      // Swap pastTensors -> present tensors, disposing old empty past immediately.
      const nextPast: Record<string, ort.Tensor> = {};
      for (let i = 0; i < N_LAYERS; i++) {
        nextPast[`past_key_${i}`] = prefillOut[`present_key_${i}`];
        nextPast[`past_value_${i}`] = prefillOut[`present_value_${i}`];
      }
      disposeMap(pastTensors);
      pastTensors = nextPast;
    } catch (err) {
      if (prefillOut) {
        for (const v of Object.values(prefillOut)) {
          try {
            v.dispose();
          } catch {
            // ignore
          }
        }
      }
      throw err;
    } finally {
      pIdsTensor.dispose();
      pPosTensor.dispose();
    }
    prefillMs = performance.now() - pfStart;

    // 2. Autoregressive decode loop (T_new = 1 per step).
    for (let step = 0; step < maxNewTokens; step++) {
      if (step > 0) {
        await new Promise<void>((resolve) => setTimeout(resolve, 0));
      }
      if (genCancelled) {
        stopReason = "cancelled";
        break;
      }

      const nextTok = selectNextToken(
        lastLogitsCopy,
        sampling.penaltyScope === "generated" ? generatedIds : [...promptIds, ...generatedIds],
        sampling,
      );
      if (ttftMs === null) {
        ttftMs = performance.now() - startTime;
      }

      generatedIds.push(nextTok);
      self.postMessage({
        type: "token",
        requestId,
        tokenId: nextTok,
        step,
        stepMs: step === 0 ? prefillMs : stepLatenciesMs[stepLatenciesMs.length - 1] ?? 0,
      });

      if (nextTok === EOS_TOKEN_ID) {
        stopReason = "eos";
        break;
      }
      if (step + 1 >= maxNewTokens) {
        break;
      }

      // Advance KV cache by exactly 1 token at absolute position `pLen + step`.
      const absPos = pLen + step;
      const dIdsTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(nextTok)]), [1, 1]);
      const dPosTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(absPos)]), [1, 1]);
      const ds = performance.now();
      let decOut: ort.InferenceSession.OnnxValueMapType | null = null;
      try {
        decOut = await session.run({
          input_ids: dIdsTensor,
          position_ids: dPosTensor,
          ...pastTensors,
        });
        const logitsTensor = decOut.logits;
        lastLogitsCopy = new Float32Array(logitsTensor.data as Float32Array);
        logitsTensor.dispose();

        const nextPast: Record<string, ort.Tensor> = {};
        for (let i = 0; i < N_LAYERS; i++) {
          nextPast[`past_key_${i}`] = decOut[`present_key_${i}`];
          nextPast[`past_value_${i}`] = decOut[`present_value_${i}`];
        }
        disposeMap(pastTensors);
        pastTensors = nextPast;
      } catch (err) {
        if (decOut) {
          for (const v of Object.values(decOut)) {
            try {
              v.dispose();
            } catch {
              // ignore
            }
          }
        }
        throw err;
      } finally {
        dIdsTensor.dispose();
        dPosTensor.dispose();
      }
      stepLatenciesMs.push(performance.now() - ds);
    }

    const totalMs = performance.now() - startTime;
    self.postMessage({
      type: "done",
      requestId,
      stopReason,
      promptIds,
      generatedIds,
      text: tokenizer.decode(generatedIds, true),
      prefillMs,
      ttftMs,
      totalMs,
      tokensPerSec: totalMs > 0 ? (generatedIds.length / totalMs) * 1000 : null,
      stepLatenciesMs,
    });
  } catch (err) {
    self.postMessage({
      type: "generateError",
      requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    disposeMap(pastTensors);
    activeGenId = null;
    genCancelled = false;
  }
}

self.onmessage = async (ev: MessageEvent<KvWorkerCommand>): Promise<void> => {
  const cmd = ev.data;
  if (cmd.type === "load") {
    await handleLoad(cmd);
  } else if (cmd.type === "generate") {
    if (!tokenizer) {
      self.postMessage({ type: "generateError", requestId: cmd.requestId, message: "Model not loaded." });
      return;
    }
    const prompt = prepareSingleTurnPrompt(tokenizer, cmd.question, cmd.maxNewTokens, CONTEXT_LENGTH);
    if (!prompt.ok) {
      self.postMessage({
        type: "generateError",
        requestId: cmd.requestId,
        message: prompt.error ?? "Invalid prompt.",
      });
      return;
    }
    await runGeneration(cmd.requestId, prompt.promptIds, cmd.maxNewTokens, cmd.sampling);
  } else if (cmd.type === "generateRawIds") {
    await runGeneration(cmd.requestId, cmd.promptIds, cmd.maxNewTokens, cmd.sampling);
  } else if (cmd.type === "cancelGenerate") {
    if (activeGenId === cmd.requestId) {
      genCancelled = true;
    }
  } else if (cmd.type === "dispose") {
    genCancelled = true;
    if (session) {
      await session.release();
      session = null;
    }
    tokenizer = null;
  }
};
