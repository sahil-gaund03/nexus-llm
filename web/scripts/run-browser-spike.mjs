import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const distDir = resolve(root, "dist");

const EXPORT_DIR =
  process.env.NEXUS_EXPORT_DIR ??
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\gen0_export_exp1b";
const TOK_PATH =
  process.env.NEXUS_TOKENIZER_JSON ??
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\closure_audit\\tok\\tokenizer.json";
const MODEL_PATH = resolve(EXPORT_DIR, "model_fp32.onnx");
const REF_PATH = resolve(EXPORT_DIR, "browser_parity_reference.json");
const OUT_JSON = resolve(EXPORT_DIR, "phase2_browser_spike_results.json");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".onnx": "application/octet-stream",
};

const modelBytes = readFileSync(MODEL_PATH);
const tokBytes = readFileSync(TOK_PATH);
const refs = JSON.parse(readFileSync(REF_PATH, "utf-8"));
const tamperedBytes = Buffer.from(modelBytes);
tamperedBytes[tamperedBytes.length >> 1] ^= 0xff; // Flip 1 byte in memory only.

const artifactRequests = [];
const server = createServer((req, res) => {
  const urlPath = (req.url ?? "/").split("?")[0];
  if (urlPath.startsWith("/artifacts/")) {
    artifactRequests.push(urlPath);
  }
  if (urlPath === "/artifacts/model_fp32.onnx") {
    res.writeHead(200, {
      "content-type": "application/octet-stream",
      "content-length": String(modelBytes.byteLength),
    });
    res.end(modelBytes);
    return;
  }
  if (urlPath === "/artifacts/tampered_model.onnx") {
    res.writeHead(200, {
      "content-type": "application/octet-stream",
      "content-length": String(tamperedBytes.byteLength),
    });
    res.end(tamperedBytes);
    return;
  }
  if (urlPath === "/artifacts/tokenizer.json") {
    res.writeHead(200, {
      "content-type": "application/json",
      "content-length": String(tokBytes.byteLength),
    });
    res.end(tokBytes);
    return;
  }

  const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
  const filePath = resolve(distDir, rel);
  if (!filePath.startsWith(distDir) || !existsSync(filePath) || !statSync(filePath).isFile()) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  const body = readFileSync(filePath);
  res.writeHead(200, { "content-type": MIME[extname(filePath)] ?? "application/octet-stream" });
  res.end(body);
});

await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;
const cacheName = "nexus-phase2-spike-cache-v1";

const chromePath = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ["--enable-precise-memory-info", "--no-sandbox"],
});

const results = {
  timestampUtc: new Date().toISOString(),
  browserVersion: browser.version(),
  preloadCheck: null,
  tamperTest: null,
  coldLoad: null,
  cacheHitLoad: null,
  greedyParity: [],
  cancellationTest: null,
  budgetGuardTest: null,
  lengthSnapshots: [],
  heapStability20Turns: null,
};

try {
  const context = await browser.newContext();
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("pageerror", (e) => consoleErrors.push(e.message));

  await page.goto(baseUrl, { waitUntil: "networkidle" });
  await page.waitForFunction(() => Boolean(window.__nexusSpike));
  await page.evaluate((cn) => window.__nexusSpike.clearCache(cn), cacheName);
  results.preloadCheck = {
    artifactRequestsOnHomeLoad: artifactRequests.length,
    passed: artifactRequests.length === 0,
  };
  console.log("PRELOAD CHECK:", results.preloadCheck);

  // 1. Tamper test (must fail SHA-256 before ORT init and not cache bad model).
  const tamper = await page.evaluate(
    ([mUrl, tUrl, cn]) => window.__nexusSpike.load(mUrl, tUrl, cn),
    [`${baseUrl}/artifacts/tampered_model.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  results.tamperTest = {
    eventType: tamper.result.type,
    message: tamper.result.message,
    statesSeen: tamper.states,
    refusedInit: tamper.result.type === "loadError" && !tamper.states.includes("INITIALIZING"),
  };
  console.log("TAMPER TEST:", results.tamperTest);

  // 2. Cold real FP32 ONNX load + SHA-256 verify + single-threaded SIMD WASM init.
  const cold = await page.evaluate(
    ([mUrl, tUrl, cn]) => window.__nexusSpike.load(mUrl, tUrl, cn),
    [`${baseUrl}/artifacts/model_fp32.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  if (cold.result.type !== "loaded") {
    throw new Error(`Cold load failed: ${JSON.stringify(cold)}`);
  }
  results.coldLoad = { statesSeen: cold.states, metrics: cold.result.metrics };
  console.log("COLD LOAD:", results.coldLoad);

  // 3. Cache-hit load check after full page reload.
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForFunction(() => Boolean(window.__nexusSpike));
  const reqBeforeCacheLoad = artifactRequests.length;
  const cached = await page.evaluate(
    ([mUrl, tUrl, cn]) => window.__nexusSpike.load(mUrl, tUrl, cn),
    [`${baseUrl}/artifacts/model_fp32.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  if (cached.result.type !== "loaded") {
    throw new Error(`Cache-hit load failed: ${JSON.stringify(cached)}`);
  }
  results.cacheHitLoad = {
    statesSeen: cached.states,
    newArtifactNetworkRequests: artifactRequests.length - reqBeforeCacheLoad,
    modelCacheHit: cached.result.metrics.modelCacheHit,
    tokenizerCacheHit: cached.result.metrics.tokenizerCacheHit,
    verifyMs: cached.result.metrics.modelVerifyMs,
    initMs: cached.result.metrics.initMs,
  };
  console.log("CACHE HIT LOAD:", results.cacheHitLoad);

  // 4. Greedy token-for-token parity vs Python reference (all 8: 4 items x rep 1.0 & 1.12).
  for (const [key, ref] of Object.entries(refs)) {
    const question = ref.prompt.replace(/^Question:\s*/, "").replace(/\nAnswer:$/, "");
    const out = await page.evaluate(
      ([id, q, rep]) => window.__nexusSpike.generate(id, q, 192, rep, 0.0),
      [`parity_${key}`, question, ref.rep],
    );
    if (out.type !== "done") throw new Error(`Parity failed on ${key}: ${JSON.stringify(out)}`);
    const exactPromptMatch = JSON.stringify(out.promptIds) === JSON.stringify(ref.prompt_ids);
    const exactGenMatch = JSON.stringify(out.generatedIds) === JSON.stringify(ref.gen_ids);
    let firstDiff = null;
    for (let i = 0; i < Math.max(out.generatedIds.length, ref.gen_ids.length); i++) {
      if (out.generatedIds[i] !== ref.gen_ids[i]) {
        firstDiff = i;
        break;
      }
    }
    const sortedSteps = [...out.stepLatenciesMs].sort((a, b) => a - b);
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
      ttftMs: Math.round(out.ttftMs ?? -1),
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
      stepMinMs: Number((sortedSteps[0] ?? 0).toFixed(1)),
      stepMedianMs: Number((sortedSteps[sortedSteps.length >> 1] ?? 0).toFixed(1)),
      stepMaxMs: Number((sortedSteps[sortedSteps.length - 1] ?? 0).toFixed(1)),
    };
    results.greedyParity.push(row);
    console.log("PARITY:", row);
  }

  // 5. Length preset snapshots (64, 128, 192) on math_01 at T=0.0, rep=1.12.
  for (const maxLen of [64, 128, 192]) {
    const out = await page.evaluate(
      ([id, q, n]) => window.__nexusSpike.generate(id, q, n, 1.12, 0.0),
      [`len_${maxLen}`, "Solve for x: 2x + 5 = 15.", maxLen],
    );
    results.lengthSnapshots.push({
      maxNewTokens: maxLen,
      generated: out.generatedIds.length,
      stopReason: out.stopReason,
      ttftMs: Math.round(out.ttftMs ?? -1),
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
    });
  }
  console.log("LENGTH SNAPSHOTS:", results.lengthSnapshots);

  // 6. Between-step cancellation test + recovery check.
  const cancelRes = await page.evaluate(() =>
    window.__nexusSpike.generateAndCancelAfter("cancel_test", "Explain the water cycle.", 192, 3),
  );
  const afterCancel = await page.evaluate(() =>
    window.__nexusSpike.generate("after_cancel", "What is photosynthesis?", 16, 1.12, 0.0),
  );
  results.cancellationTest = {
    seenTokensBeforeStop: cancelRes.seenTokensBeforeStop,
    stopReason: cancelRes.res.stopReason,
    generatedLen: cancelRes.res.generatedIds.length,
    recoveredAfterCancel: afterCancel.type === "done" && afterCancel.generatedIds.length === 16,
  };
  console.log("CANCELLATION:", results.cancellationTest);

  // 7. Oversized prompt budget guard test (no silent truncation).
  const budgetErr = await page.evaluate((q) =>
    window.__nexusSpike.generate("budget_guard", q, 192, 1.12, 0.0),
    "photosynthesis ".repeat(400),
  );
  results.budgetGuardTest = {
    rejected: budgetErr.type === "generateError",
    message: budgetErr.message,
  };
  console.log("BUDGET GUARD:", results.budgetGuardTest);

  // 8. 20-turn JS heap stability check (single-turn isolation check: identical prompt yields identical output).
  const heapSamples = [];
  const firstRunIds = [];
  let identicalOnTurn20 = false;
  for (let t = 1; t <= 20; t++) {
    const out = await page.evaluate(
      (i) => window.__nexusSpike.generate(`heap_${i}`, "Define a prime number.", 16, 1.12, 0.0),
      t,
    );
    if (t === 1) firstRunIds.push(...out.generatedIds);
    if (t === 20) {
      identicalOnTurn20 = JSON.stringify(out.generatedIds) === JSON.stringify(firstRunIds);
    }
    if (t === 1 || t % 5 === 0) {
      const heap = await page.evaluate(() => window.__nexusSpike.getHeapBytes());
      heapSamples.push({ turn: t, jsHeapMB: heap ? Number((heap / (1024 * 1024)).toFixed(2)) : null });
    }
  }
  results.heapStability20Turns = {
    turnsRun: 20,
    identicalSingleTurnOutputOnTurn20: identicalOnTurn20,
    heapSamples,
  };
  results.consoleErrors = consoleErrors;
  console.log("HEAP STABILITY:", results.heapStability20Turns);

  writeFileSync(OUT_JSON, JSON.stringify(results, null, 2), "utf-8");
  console.log("Saved results to", OUT_JSON);
} finally {
  await browser.close();
  server.close();
}
