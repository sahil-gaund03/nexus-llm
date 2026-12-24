import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const distDir = resolve(root, "dist");

const BASE_EXP =
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\gen0_export_exp1b";
const KV_EXP =
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\gen0_export_exp1b_kv";
const TOK_PATH =
  "C:\\Users\\sahil\\.gemini\\antigravity\\brain\\326f1108-d5dc-42d9-a8d9-a26f16748865\\scratch\\closure_audit\\tok\\tokenizer.json";

const kvModelBytes = readFileSync(resolve(KV_EXP, "model_kv_fp32_exp.onnx"));
const statelessModelBytes = readFileSync(resolve(BASE_EXP, "model_fp32.onnx"));
const tokBytes = readFileSync(TOK_PATH);
const refs = JSON.parse(readFileSync(resolve(BASE_EXP, "browser_parity_reference.json"), "utf-8"));
const tamperedKvBytes = Buffer.from(kvModelBytes);
tamperedKvBytes[tamperedKvBytes.length >> 1] ^= 0xff;
const outJson = resolve(KV_EXP, "phase2c_regression_results.json");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".json": "application/json",
};

const artifactRequests = [];
const server = createServer((req, res) => {
  const urlPath = (req.url ?? "/").split("?")[0];
  if (urlPath.startsWith("/artifacts/")) artifactRequests.push(urlPath);
  if (urlPath === "/artifacts/model_kv.onnx") {
    res.writeHead(200, { "content-type": "application/octet-stream", "content-length": String(kvModelBytes.byteLength) });
    return res.end(kvModelBytes);
  }
  if (urlPath === "/artifacts/tampered_kv.onnx") {
    res.writeHead(200, { "content-type": "application/octet-stream", "content-length": String(tamperedKvBytes.byteLength) });
    return res.end(tamperedKvBytes);
  }
  if (urlPath === "/artifacts/model_stateless.onnx") {
    res.writeHead(200, { "content-type": "application/octet-stream", "content-length": String(statelessModelBytes.byteLength) });
    return res.end(statelessModelBytes);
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
const cacheName = "nexus-phase2c-regression-cache-v1";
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
  await page.waitForFunction(() => Boolean(window.__nexus));
  await page.evaluate((cn) => window.__nexus.clearCache(cn), cacheName);

  const results = {
    timestampUtc: new Date().toISOString(),
    browserVersion: browser.version(),
    preloadCheck: { artifactRequestsOnHomeLoad: artifactRequests.length, passed: artifactRequests.length === 0 },
    tamperKvTest: null,
    concurrentMutexLoad: null,
    cacheHitReload: null,
    sequentialReloadWhileReady: null,
    kvGreedyParity: [],
    lengthSnapshots: [],
    boundary512Test: null,
    budgetGuardTest: null,
    cacheIsolationTest: null,
    cancellationTest: null,
    heapStability20Turns: null,
    statelessFallbackSmoke: null,
    consoleErrors,
  };
  console.log("PRELOAD:", results.preloadCheck);

  // 1. KV tamper test via loader.ts (must reject before ORT init and not cache bad model).
  const tamper = await page.evaluate(
    ([m, t, cn]) => window.__nexus.load(m, t, "kv", cn),
    [`${baseUrl}/artifacts/tampered_kv.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  results.tamperKvTest = {
    eventType: tamper.result.type,
    message: tamper.result.message,
    refusedInit: tamper.result.type === "loadError" && !tamper.states.includes("INITIALIZING"),
  };
  console.log("TAMPER KV:", results.tamperKvTest);

  // 2. Concurrent double-load mutex test (real KV cold load + overlapping duplicate load).
  const dbl = await page.evaluate(
    ([m, t, cn]) => window.__nexus.doubleLoadMutexTest(m, t, "kv", cn),
    [`${baseUrl}/artifacts/model_kv.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  const loadedEv = dbl.find((e) => e.type === "loaded");
  const mutexErrEv = dbl.find((e) => e.type === "loadError");
  results.concurrentMutexLoad = {
    oneSucceeded: Boolean(loadedEv),
    oneRejectedByMutex: Boolean(mutexErrEv && /already in progress/i.test(mutexErrEv.message)),
    loadedMetrics: loadedEv?.metrics ?? null,
    rejectedMessage: mutexErrEv?.message ?? null,
  };
  console.log("MUTEX DOUBLE LOAD:", results.concurrentMutexLoad);

  // 3. Full page reload -> Cache API hit + re-verify before ORT init.
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForFunction(() => Boolean(window.__nexus));
  const reqBefore = artifactRequests.length;
  const cached = await page.evaluate(
    ([m, t, cn]) => window.__nexus.load(m, t, "kv", cn),
    [`${baseUrl}/artifacts/model_kv.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  results.cacheHitReload = {
    passed: cached.result.type === "loaded",
    newNetworkRequests: artifactRequests.length - reqBefore,
    modelCacheHit: cached.result.metrics?.modelCacheHit ?? false,
    tokenizerCacheHit: cached.result.metrics?.tokenizerCacheHit ?? false,
    verifyMs: Math.round(cached.result.metrics?.modelVerifyMs ?? -1),
    initMs: Math.round(cached.result.metrics?.initMs ?? -1),
  };
  console.log("CACHE HIT RELOAD:", results.cacheHitReload);

  // 4. Repeated sequential reload while READY (releases previous session cleanly).
  const reloadReady = await page.evaluate(
    ([m, t, cn]) => window.__nexus.load(m, t, "kv", cn),
    [`${baseUrl}/artifacts/model_kv.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  results.sequentialReloadWhileReady = {
    passed: reloadReady.result.type === "loaded" && reloadReady.result.metrics.provider === "wasm-simd-1thread-kv",
    modelCacheHit: reloadReady.result.metrics?.modelCacheHit ?? false,
    initMs: Math.round(reloadReady.result.metrics?.initMs ?? -1),
  };
  console.log("SEQUENTIAL RELOAD:", results.sequentialReloadWhileReady);

  // 5. All 8 exact greedy parity tests on canonical KV mode.
  for (const [key, ref] of Object.entries(refs)) {
    const q = ref.prompt.replace(/^Question:\s*/, "").replace(/\nAnswer:$/, "");
    const out = await page.evaluate(
      ([id, question, rep]) => window.__nexus.generate(id, question, 192, rep, 0.0),
      [`reg_${key}`, q, ref.rep],
    );
    const exactGenMatch = JSON.stringify(out.generatedIds) === JSON.stringify(ref.gen_ids);
    const row = {
      key,
      engineMode: out.engineMode,
      exactPromptMatch: JSON.stringify(out.promptIds) === JSON.stringify(ref.prompt_ids),
      exactGenMatch,
      len: out.generatedIds.length,
      stopReason: out.stopReason,
      prefillMs: Math.round(out.prefillMs ?? -1),
      ttftMs: Math.round(out.ttftMs ?? -1),
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
    };
    results.kvGreedyParity.push(row);
    console.log("PARITY:", row);
  }

  // 6. Length snapshots (64, 128, 192).
  for (const maxLen of [64, 128, 192]) {
    const out = await page.evaluate(
      ([id, q, n]) => window.__nexus.generate(id, q, n, 1.12, 0.0),
      [`reg_len_${maxLen}`, "Solve for x: 2x + 5 = 15.", maxLen],
    );
    results.lengthSnapshots.push({
      maxNewTokens: maxLen,
      generated: out.generatedIds.length,
      stopReason: out.stopReason,
      totalMs: Math.round(out.totalMs),
      tokensPerSec: Number((out.tokensPerSec ?? 0).toFixed(2)),
    });
  }
  console.log("LENGTH SNAPSHOTS:", results.lengthSnapshots);

  // 7. Exact 512 boundary + oversized prompt budget guard.
  const ids511 = Array.from({ length: 511 }, (_, i) => 20 + (i % 300));
  const b512 = await page.evaluate((a) => window.__nexus.generateRawIds("reg_b512", a, 1, 1.12, 0.0), ids511);
  const b513 = await page.evaluate((a) => window.__nexus.generateRawIds("reg_b513", a, 2, 1.12, 0.0), ids511);
  results.boundary512Test = {
    len511Plus1Ok: b512.type === "done" && b512.generatedIds.length === 1,
    len511Plus2Rejected: b513.type === "generateError",
  };
  const guard = await page.evaluate(
    (q) => window.__nexus.generate("reg_guard", q, 192, 1.12, 0.0),
    "photosynthesis ".repeat(400),
  );
  results.budgetGuardTest = { rejected: guard.type === "generateError", message: guard.message };
  console.log("BOUNDARY & GUARD:", results.boundary512Test, results.budgetGuardTest);

  // 8. Cache isolation (A -> B -> A).
  const a1 = await page.evaluate(() => window.__nexus.generate("iso_a1", "Solve for x: 2x + 5 = 15.", 48, 1.12, 0.0));
  const b1 = await page.evaluate(() => window.__nexus.generate("iso_b1", "Explain the difference between RAM and storage.", 64, 1.12, 0.0));
  const a2 = await page.evaluate(() => window.__nexus.generate("iso_a2", "Solve for x: 2x + 5 = 15.", 48, 1.12, 0.0));
  results.cacheIsolationTest = {
    a1MatchesRef: JSON.stringify(a1.generatedIds) === JSON.stringify(refs["math_01_rep1.12"].gen_ids.slice(0, 48)),
    a1EqualsA2: JSON.stringify(a1.generatedIds) === JSON.stringify(a2.generatedIds),
    bDiffersFromA: JSON.stringify(b1.generatedIds.slice(0, 48)) !== JSON.stringify(a1.generatedIds),
  };
  console.log("CACHE ISOLATION:", results.cacheIsolationTest);

  // 9. Cancellation & recovery.
  const cRes = await page.evaluate(() => window.__nexus.cancelAfter("reg_cancel", "Explain the water cycle.", 192, 3));
  const rec = await page.evaluate(() => window.__nexus.generate("reg_rec", "Solve for x: 2x + 5 = 15.", 16, 1.12, 0.0));
  results.cancellationTest = {
    seen: cRes.seen,
    stopReason: cRes.res.stopReason,
    len: cRes.res.generatedIds.length,
    totalMs: Math.round(cRes.res.totalMs),
    recoveryExact16Match: JSON.stringify(rec.generatedIds) === JSON.stringify(refs["math_01_rep1.12"].gen_ids.slice(0, 16)),
  };
  console.log("CANCELLATION:", results.cancellationTest);

  // 10. 20-turn JS heap stability.
  const heapSamples = [];
  let firstIds = null;
  let identicalOn20 = false;
  for (let t = 1; t <= 20; t++) {
    const out = await page.evaluate((i) => window.__nexus.generate(`h_${i}`, "Define a prime number.", 32, 1.12, 0.0), t);
    if (t === 1) firstIds = out.generatedIds;
    if (t === 20) identicalOn20 = JSON.stringify(out.generatedIds) === JSON.stringify(firstIds);
    if (t === 1 || t % 5 === 0) {
      const h = await page.evaluate(() => window.__nexus.getHeapBytes());
      heapSamples.push({ turn: t, jsHeapMB: h ? Number((h / (1024 * 1024)).toFixed(2)) : null });
    }
  }
  results.heapStability20Turns = { turnsRun: 20, identicalOnTurn20: identicalOn20, heapSamples };
  console.log("HEAP:", results.heapStability20Turns);

  // 11. Stateless reference/fallback smoke check inside same canonical worker.
  const slLoad = await page.evaluate(
    ([m, t, cn]) => window.__nexus.load(m, t, "stateless", cn),
    [`${baseUrl}/artifacts/model_stateless.onnx`, `${baseUrl}/artifacts/tokenizer.json`, cacheName],
  );
  const slGen = await page.evaluate(() =>
    window.__nexus.generate("reg_sl", "Solve for x: 2x + 5 = 15.", 16, 1.12, 0.0),
  );
  results.statelessFallbackSmoke = {
    loaded: slLoad.result.type === "loaded",
    provider: slLoad.result.metrics?.provider ?? null,
    modelSha256: slLoad.result.metrics?.modelSha256 ?? null,
    exact16Match: JSON.stringify(slGen.generatedIds) === JSON.stringify(refs["math_01_rep1.12"].gen_ids.slice(0, 16)),
    totalMs: Math.round(slGen.totalMs),
  };
  console.log("STATELESS FALLBACK:", results.statelessFallbackSmoke);

  writeFileSync(outJson, JSON.stringify(results, null, 2), "utf-8");
  console.log("Saved Phase 2C regression results to", outJson);
} finally {
  await browser.close();
  server.close();
}
