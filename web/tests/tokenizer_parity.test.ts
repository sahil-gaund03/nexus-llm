/**
 * Golden-vector parity test: browser TS ByteLevel BPE vs Python `tokenizers==0.22.2`.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { prepareSingleTurnPrompt } from "../src/inference/prompt.ts";
import { NexusByteLevelTokenizer } from "../src/inference/tokenizer.ts";

const TOK_PATH =
  process.env.NEXUS_TOKENIZER_JSON ??
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\closure_audit\\tok\\tokenizer.json";
const GOLDEN_PATH =
  process.env.NEXUS_GOLDEN_VECTORS ??
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\gen0_export_exp1b\\tokenizer_golden_vectors.json";

interface GoldenFile {
  tokenizer_sha256: string;
  vocab_size: number;
  special_token_ids: Record<string, number>;
  cases: Array<{
    id: string;
    text: string;
    ids: number[];
    decoded_keep_special: string;
    decoded_skip_special: string;
  }>;
  seam_cases: Array<{
    id: string;
    prompt: string;
    response: string;
    prompt_ids: number[];
    response_ids: number[];
    concat_matches_full: boolean;
  }>;
  streaming_utf8_check: {
    text: string;
    ids: number[];
    prefixes: Array<{ prefix_len: number; ids: number[]; decoded: string }>;
  };
}

test("matches tokenizers==0.22.2 golden vectors 100%", () => {
  const tok = NexusByteLevelTokenizer.fromJsonText(readFileSync(TOK_PATH, "utf-8"));
  const golden = JSON.parse(readFileSync(GOLDEN_PATH, "utf-8")) as GoldenFile;

  assert.equal(tok.vocabSize, golden.vocab_size);
  for (const [sp, id] of Object.entries(golden.special_token_ids)) {
    assert.equal(tok.tokenToId(sp), id, `special token ${sp} id mismatch`);
  }

  for (const c of golden.cases) {
    const gotIds = tok.encode(c.text);
    assert.deepEqual(gotIds, c.ids, `encode mismatch on ${c.id}: ${JSON.stringify(c.text)}`);
    assert.equal(
      tok.decode(gotIds, false),
      c.decoded_keep_special,
      `decode(keep_special) mismatch on ${c.id}`,
    );
    assert.equal(
      tok.decode(gotIds, true),
      c.decoded_skip_special,
      `decode(skip_special) mismatch on ${c.id}`,
    );
  }

  for (const sc of golden.seam_cases) {
    const pIds = tok.encode(sc.prompt);
    const rIds = tok.encode(sc.response);
    assert.deepEqual(pIds, sc.prompt_ids, `seam prompt mismatch ${sc.id}`);
    assert.deepEqual(rIds, sc.response_ids, `seam response mismatch ${sc.id}`);
    assert.equal(sc.concat_matches_full, true);
  }

  // Incremental streaming UTF-8 prefixes (partial multi-byte byte sequences).
  for (const pref of golden.streaming_utf8_check.prefixes) {
    assert.equal(
      tok.decode(pref.ids, true),
      pref.decoded,
      `streaming UTF-8 prefix mismatch at len=${pref.prefix_len}`,
    );
  }
});

test("single-turn prompt formatter enforces 512-token budget without truncation", () => {
  const tok = NexusByteLevelTokenizer.fromJsonText(readFileSync(TOK_PATH, "utf-8"));
  const ok = prepareSingleTurnPrompt(tok, "  What is photosynthesis?  ", 192, 512);
  assert.equal(ok.ok, true);
  assert.equal(ok.formattedPrompt, "Question: What is photosynthesis?\nAnswer:");
  assert.equal(ok.maxPromptTokens, 320);

  const empty = prepareSingleTurnPrompt(tok, "   ", 192, 512);
  assert.equal(empty.ok, false);

  const huge = prepareSingleTurnPrompt(tok, "photosynthesis ".repeat(400), 192, 512);
  assert.equal(huge.ok, false);
  assert.match(huge.error ?? "", /exceeding budget/);
});
