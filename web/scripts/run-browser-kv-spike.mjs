import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const distDir = resolve(root, "dist/kv");

const BASE_EXP =
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\gen0_export_exp1b";
const KV_EXP =
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\gen0_export_exp1b_kv";
const TOK_PATH =
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\closure_audit\\tok\\tokenizer.json";

const kvReport = JSON.parse(readFileSync(resolve(KV_EXP, "kv_parity_report.json"), "utf-8"));
const refs = JSON.parse(readFileSync(resolve(BASE_EXP, "browser_parity_reference.json"), "utf-8"));
const kvModelBytes = readFileSync(resolve(KV_EXP, kvReport.kv_onnx_file));
const tokBytes = readFileSync(TOK_PATH);
const outJson = resolve(KV_EXP, "phase2b_browser_kv_results.json");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
};

const server = createServer((req, res) => {
  const urlPath = (req.url ?? "/").split("?")[0];
  if (urlPath === "/artifacts/model_kv.onnx") {
    res.writeHead(200, { "content-type": "application/octet-stream", "content-length": String(kvModelBytes.byteLength) });
    return res.end(kvModelBytes);
  }
  if (urlPath === "/artifacts/tokenizer.json") {
    res.writeHead(200, { "content-type": "application/json", "content-length": String(tokBytes.byteLength) });
    return res.end(tokBytes);
  }
  const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
  const filePath = resolve(distDir, rel);
  if (!filePath.startsWith(distDir) || !existsSync(filePath) || !statSync(filePath).isFile()) {
    res.writeHead(404);
    return res.end("Not found");
  }
  res.writeHead(200, { "content-type": MIME[extname(filePath)] ?? "application/octet-stream" });
  res.end(readFileSync(filePath));
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const baseUrl = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({
  executablePath: "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  headless: true,
  args: ["--enable-precise-memory-info", "--no-sandbox"],
});

try {
  const page = await browser.newPage();
  const consoleErrors = [];
  page.on("pageerror", (e) => consoleErrors.push(e.message));
  await page.goto(baseUrl, { waitUntil: "networkidle" });
  await page.waitForFunction(() => Boolean(window.__nexusKv));

  const results = {
    timestampUtc: new Date().toISOString(),
    browserVersion: browser.version(),
    load: null,
    greedyParity: [],
    lengthSnapshots: [],
    promptLengthSweep: [],
    boundary512Test: null,
    cacheIsolationTest: null,
    cancellationTest: null,
    heapStability20Turns: null,
    consoleErrors,
  };

  // 1. Load & SHA-256 verify KV model.
  const loaded = await page.evaluate(
    ([mUrl, mSha, tUrl, tSha]) => window.__nexusKv.load(mUrl, mSha, tUrl, tSha),
    [
      `${baseUrl}/artifacts/model_kv.onnx`,
      kvReport.kv_onnx_sha256,
      `${baseUrl}/artifacts/tokenizer.json`,
      kvReport.tokenizer_sha256,
    ],
  );
  if (loaded.type !== "loaded") {
    throw new Error(`KV load failed: ${JSON.stringify(loaded)}`);
  }
  results.load = loaded.metrics;
  console.log("KV LOAD:", results.load);

  // 2. All 8 exact greedy parity checks vs stateless Python reference.
  for (const [key, ref] of Object.entries(refs)) {
    const question = ref.prompt.replace(/^Question:\s*/, "").replace(/\nAnswer:$/, "");
    const out = await page.evaluate(
      ([id, q, rep]) => window.__nexusKv.generate(id, q, 192, rep, 0.0),
      [`kv_${key}`, question, ref.rep],
    );
    if (out.type !== "done") throw new Error(`KV parity failed on ${key}: ${JSON.stringify(out)}`);
    const exactPromptMatch = JSON.stringify(out.promptIds) === JSON.stringify(ref.prompt_ids);
    const exactGenMatch = JSON.stringify(out.generatedIds) === JSON.stringify(ref.gen_ids);
    let firstDiff = null;
    for (let i = 0; i < Math.max(out.generatedIds.length, ref.gen_ids.length); i++) {
      if (out.generatedIds[i] !== ref.gen_ids[i]) {
        firstDiff = i;
        break;
      }
    }
    const sorted = [...out.stepLatenciesMs].sort((a, b) => a - b);
    const row = {
      key,
      id: ref.id,
      rep: ref.rep,
      exactPromptMatch,
      exactGenMatch,
      firstDivergenceStep: firstDiff,
      browserLen: out.generatedIds.length,
      pyLen: ref.gen_ids.length,
      stopReason: out.stopReason,
      prefillMs: Math.round(out.prefillMs),
      ttftMs: Math.round(out.ttftMs ?? -1),
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
      decodeMinMs: Number((sorted[0] ?? 0).toFixed(1)),
      decodeMedianMs: Number((sorted[sorted.length >> 1] ?? 0).toFixed(1)),
      decodeMaxMs: Number((sorted[sorted.length - 1] ?? 0).toFixed(1)),
    };
    results.greedyParity.push(row);
    console.log("KV PARITY:", row);
  }

  // 3. Length snapshots (64, 128, 192) on math_01 at T=0.0, rep=1.12.
  for (const maxLen of [64, 128, 192]) {
    const out = await page.evaluate(
      ([id, q, n]) => window.__nexusKv.generate(id, q, n, 1.12, 0.0),
      [`kv_len_${maxLen}`, "Solve for x: 2x + 5 = 15.", maxLen],
    );
    results.lengthSnapshots.push({
      maxNewTokens: maxLen,
      generated: out.generatedIds.length,
      stopReason: out.stopReason,
      prefillMs: Math.round(out.prefillMs),
      ttftMs: Math.round(out.ttftMs ?? -1),
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
    });
  }
  console.log("KV LENGTH SNAPSHOTS:", results.lengthSnapshots);

  // 4. Prompt-length sweep (P = 16, 64, 128, 320) generating 64 tokens each.
  for (const pLen of [16, 64, 128, 320]) {
    const ids = Array.from({ length: pLen }, (_, i) => 10 + (i % 200));
    const out = await page.evaluate(
      ([id, arr]) => window.__nexusKv.generateRawIds(id, arr, 64, 1.12, 0.0),
      [`kv_plen_${pLen}`, ids],
    );
    if (out.type !== "done") throw new Error(`Prompt sweep ${pLen} failed: ${JSON.stringify(out)}`);
    const sorted = [...out.stepLatenciesMs].sort((a, b) => a - b);
    results.promptLengthSweep.push({
      promptLen: pLen,
      generated: out.generatedIds.length,
      prefillMs: Math.round(out.prefillMs),
      ttftMs: Math.round(out.ttftMs ?? -1),
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
      decodeMedianMs: Number((sorted[sorted.length >> 1] ?? 0).toFixed(1)),
    });
  }
  console.log("PROMPT SWEEP:", results.promptLengthSweep);

  // 5. Exact 512 context boundary test (511 prompt + 1 new = 512).
  const ids511 = Array.from({ length: 511 }, (_, i) => 20 + (i % 300));
  const b512 = await page.evaluate(
    (arr) => window.__nexusKv.generateRawIds("kv_b512", arr, 1, 1.12, 0.0),
    ids511,
  );
  const b513 = await page.evaluate(
    (arr) => window.__nexusKv.generateRawIds("kv_b513", arr, 2, 1.12, 0.0),
    ids511,
  );
  results.boundary512Test = {
    len511Plus1Ok: b512.type === "done" && b512.generatedIds.length === 1,
    len511Plus1TotalMs: b512.type === "done" ? Math.round(b512.totalMs) : null,
    len511Plus2Rejected: b513.type === "generateError",
  };
  console.log("BOUNDARY 512:", results.boundary512Test);

  // 6. Cache isolation test: A -> B (completely different long prompt) -> A again.
  const runA1 = await page.evaluate(() =>
    window.__nexusKv.generate("iso_a1", "Solve for x: 2x + 5 = 15.", 48, 1.12, 0.0),
  );
  const runB = await page.evaluate(() =>
    window.__nexusKv.generate("iso_b", "Explain the difference between RAM and storage.", 64, 1.12, 0.0),
  );
  const runA2 = await page.evaluate(() =>
    window.__nexusKv.generate("iso_a2", "Solve for x: 2x + 5 = 15.", 48, 1.12, 0.0),
  );
  const expectedA = refs["math_01_rep1.12"].gen_ids.slice(0, 48);
  results.cacheIsolationTest = {
    a1MatchesRef: JSON.stringify(runA1.generatedIds) === JSON.stringify(expectedA),
    a1EqualsA2: JSON.stringify(runA1.generatedIds) === JSON.stringify(runA2.generatedIds),
    bDiffersFromA: JSON.stringify(runB.generatedIds.slice(0, 48)) !== JSON.stringify(runA1.generatedIds),
  };
  console.log("CACHE ISOLATION:", results.cacheIsolationTest);

  // 7. Cancellation & recovery test.
  const cRes = await page.evaluate(() =>
    window.__nexusKv.cancelAfter("kv_cancel", "Explain the water cycle.", 192, 3),
  );
  const afterCancel = await page.evaluate(() =>
    window.__nexusKv.generate("kv_after_cancel", "Solve for x: 2x + 5 = 15.", 16, 1.12, 0.0),
  );
  results.cancellationTest = {
    seenTokensBeforeStop: cRes.seen,
    stopReason: cRes.res.stopReason,
    generatedLen: cRes.res.generatedIds.length,
    totalMs: Math.round(cRes.res.totalMs),
    recoveryExact16Match:
      JSON.stringify(afterCancel.generatedIds) === JSON.stringify(refs["math_01_rep1.12"].gen_ids.slice(0, 16)),
  };
  console.log("KV CANCELLATION:", results.cancellationTest);

  // 8. 20-turn heap stability check.
  const heapSamples = [];
  let firstIds = null;
  let identicalOn20 = false;
  for (let t = 1; t <= 20; t++) {
    const out = await page.evaluate(
      (i) => window.__nexusKv.generate(`kv_h_${i}`, "Define a prime number.", 32, 1.12, 0.0),
      t,
    );
    if (t === 1) firstIds = out.generatedIds;
    if (t === 20) identicalOn20 = JSON.stringify(out.generatedIds) === JSON.stringify(firstIds);
    if (t === 1 || t % 5 === 0) {
      const h = await page.evaluate(() => window.__nexusKv.getHeapBytes());
      heapSamples.push({ turn: t, jsHeapMB: h ? Number((h / (1024 * 1024)).toFixed(2)) : null });
    }
  }
  results.heapStability20Turns = { turnsRun: 20, identicalOnTurn20: identicalOn20, heapSamples };
  console.log("KV HEAP STABILITY:", results.heapStability20Turns);

  writeFileSync(outJson, JSON.stringify(results, null, 2), "utf-8");
  console.log("Saved KV browser results to", outJson);
} finally {
  await browser.close();
  server.close();
}
