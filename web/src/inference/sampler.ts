/**
 * Sampling & repetition-penalty controller matching `nexus/evaluation/generate.py`.
 */

export interface SamplingConfig {
  temperature: number;
  topK?: number | null;
  repetitionPenalty: number;
  penaltyScope: "generated" | "all";
}

export function selectNextToken(
  rawLogits: Float32Array,
  seenIds: readonly number[],
  config: SamplingConfig,
): number {
  const { temperature, topK, repetitionPenalty } = config;
  const vocabSize = rawLogits.length;

  let logits: Float32Array;
  if (repetitionPenalty !== 1.0 && seenIds.length > 0) {
    logits = new Float32Array(rawLogits);
    const unique = new Set<number>(seenIds);
    for (const id of unique) {
      if (id >= 0 && id < vocabSize) {
        const v = logits[id];
        logits[id] = v > 0 ? v / repetitionPenalty : v * repetitionPenalty;
      }
    }
  } else {
    logits = rawLogits;
  }

  if (temperature <= 0.0) {
    let bestId = 0;
    let bestVal = logits[0];
    for (let i = 1; i < vocabSize; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestId = i;
      }
    }
    return bestId;
  }

  // Scaled top-k sampling path retained for future validation (not locked as default).
  const scaled = new Float32Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) {
    scaled[i] = logits[i] / temperature;
  }

  let indices = Array.from({ length: vocabSize }, (_, i) => i);
  if (topK !== undefined && topK !== null && topK > 0 && topK < vocabSize) {
    indices.sort((a, b) => scaled[b] - scaled[a]);
    indices = indices.slice(0, topK);
  }

  let maxLogit = -Infinity;
  for (const idx of indices) {
    if (scaled[idx] > maxLogit) maxLogit = scaled[idx];
  }
  const probs = new Float64Array(indices.length);
  let sum = 0;
  for (let i = 0; i < indices.length; i++) {
    const p = Math.exp(scaled[indices[i]] - maxLogit);
    probs[i] = p;
    sum += p;
  }

  const r = Math.random() * sum;
  let acc = 0;
  for (let i = 0; i < indices.length; i++) {
    acc += probs[i];
    if (r <= acc) return indices[i];
  }
  return indices[indices.length - 1];
}
