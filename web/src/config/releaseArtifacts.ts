/**
 * Trusted application-pinned artifact configuration for NEXUS Gen-0 v0.1.
 * Expected SHA-256 digests are compiled into app code (never trusted solely from a remote manifest).
 */

export interface ArtifactEntry {
  readonly key: string;
  readonly filename: string;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
}

export interface ModelArtifactEntry extends ArtifactEntry {
  readonly kvCache: boolean;
  readonly nLayers: number;
  readonly nHeads: number;
  readonly headDim: number;
}

export type EngineMode = "kv" | "stateless";

export const NEXUS_GEN0_RELEASE_CONFIG = {
  releaseId: "nexus-gen0-exp1b-fp32-kv-v1",
  modelName: "nexus-20m",
  candidateRun: "exp1b_curated_sft_run",
  contextLength: 512,
  vocabSize: 8000,
  padTokenId: 0,
  unkTokenId: 1,
  bosTokenId: 2,
  eosTokenId: 3,
  sourceCheckpointSha256: "a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872",
  defaultEngineMode: "kv" as EngineMode,
  kvModel: {
    key: "model_kv",
    filename: "model_kv_fp32_exp.onnx",
    expectedBytes: 82209937,
    expectedSha256: "fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90",
    kvCache: true,
    nLayers: 8,
    nHeads: 6,
    headDim: 64,
  } satisfies ModelArtifactEntry,
  statelessModel: {
    key: "model_stateless",
    filename: "model_fp32.onnx",
    expectedBytes: 82515843,
    expectedSha256: "248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6",
    kvCache: false,
    nLayers: 8,
    nHeads: 6,
    headDim: 64,
  } satisfies ModelArtifactEntry,
  externalDataFiles: [] as readonly ArtifactEntry[],
  tokenizer: {
    key: "tokenizer",
    filename: "tokenizer.json",
    expectedBytes: 539594,
    expectedSha256: "ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189",
  } satisfies ArtifactEntry,
} as const;

export function getModelArtifact(mode: EngineMode): ModelArtifactEntry {
  return mode === "stateless"
    ? NEXUS_GEN0_RELEASE_CONFIG.statelessModel
    : NEXUS_GEN0_RELEASE_CONFIG.kvModel;
}
