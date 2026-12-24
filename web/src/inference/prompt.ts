/**
 * Training-compatible single-turn SFT prompt formatter and 512-token budget validator.
 * Mirrors `nexus/data/sft.py:format_sft_prompt` (`ByteLevel(add_prefix_space=false)`).
 * Previous conversation turns are intentionally excluded in Gen-0 v0.1.
 */

import type { NexusByteLevelTokenizer } from "./tokenizer.ts";

export interface PromptBudgetResult {
  readonly formattedPrompt: string;
  readonly promptIds: number[];
  readonly promptTokens: number;
  readonly reservedOutputTokens: number;
  readonly maxPromptTokens: number;
  readonly ok: boolean;
  readonly error?: string;
}

export function formatSftPrompt(question: string): string {
  return `Question: ${question.trim()}\nAnswer:`;
}

export function prepareSingleTurnPrompt(
  tokenizer: NexusByteLevelTokenizer,
  question: string,
  maxNewTokens: number,
  contextLength = 512,
): PromptBudgetResult {
  const trimmed = question.trim();
  const formattedPrompt = formatSftPrompt(trimmed);
  const maxPromptTokens = contextLength - maxNewTokens;

  if (!trimmed) {
    return {
      formattedPrompt,
      promptIds: [],
      promptTokens: 0,
      reservedOutputTokens: maxNewTokens,
      maxPromptTokens,
      ok: false,
      error: "Prompt cannot be empty.",
    };
  }
  if (maxNewTokens < 1 || maxNewTokens >= contextLength) {
    return {
      formattedPrompt,
      promptIds: [],
      promptTokens: 0,
      reservedOutputTokens: maxNewTokens,
      maxPromptTokens,
      ok: false,
      error: `maxNewTokens (${maxNewTokens}) must be between 1 and ${contextLength - 1}.`,
    };
  }

  const promptIds = tokenizer.encode(formattedPrompt);
  if (promptIds.length > maxPromptTokens) {
    return {
      formattedPrompt,
      promptIds,
      promptTokens: promptIds.length,
      reservedOutputTokens: maxNewTokens,
      maxPromptTokens,
      ok: false,
      error: `Prompt requires ${promptIds.length} tokens, exceeding budget ${maxPromptTokens} (context ${contextLength} - max output ${maxNewTokens}). Shorten the prompt or reduce max output length.`,
    };
  }

  return {
    formattedPrompt,
    promptIds,
    promptTokens: promptIds.length,
    reservedOutputTokens: maxNewTokens,
    maxPromptTokens,
    ok: true,
  };
}
