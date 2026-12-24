import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const __dirname = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(__dirname, "..");
const outDir = resolve(webRoot, "out");
const scratchRoot =
  "C:/Users/sahil/.gemini/antigravity/brain/326f1108-d5dc-42d9-a8d9-a26f16748865/scratch";

const ARTIFACT_MAP = {
  "/artifacts/model_kv_fp32_exp.onnx": resolve(
    scratchRoot,
    "gen0_export_exp1b_kv/model_kv_fp32_exp.onnx",
  ),
  "/artifacts/model_fp32.onnx": resolve(
    scratchRoot,
    "gen0_export_exp1b/model_fp32.onnx",
  ),
  "/artifacts/tokenizer.json": resolve(scratchRoot, "closure_audit/tok/tokenizer.json"),
};

const CHROME_PATH = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const OUT_REPORT = resolve(scratchRoot, "phase3_qa_results.json");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".wasm": "application/wasm",
  ".txt": "text/plain; charset=utf-8",
  ".ico": "image/x-icon",
};

const ROUTES = [
  "/",
  "/playground/",
  "/research/",
  "/benchmarks/",
  "/architecture/",
  "/docs/",
  "/about/",
];

function startStaticServer() {
  return new Promise((resolveServer) => {
    const server = createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      if (urlPath in ARTIFACT_MAP) {
        const filePath = ARTIFACT_MAP[urlPath];
        if (!existsSync(filePath)) {
          res.writeHead(404);
          res.end("Missing scratch artifact");
          return;
        }
        const st = statSync(filePath);
        res.writeHead(200, {
          "Content-Type":
            extname(filePath) === ".json"
              ? "application/json"
              : "application/octet-stream",
          "Content-Length": String(st.size),
          "Cache-Control": "no-store",
        });
        createReadStream(filePath).pipe(res);
        return;
      }

      const rel = normalize(decodeURIComponent(urlPath)).replace(/^(\.\.(\/|\\|$))+/, "");
      let filePath = join(outDir, rel);
      if (existsSync(filePath) && statSync(filePath).isDirectory()) {
        filePath = join(filePath, "index.html");
      } else if (!existsSync(filePath) && !extname(filePath)) {
        filePath = join(outDir, rel, "index.html");
      }
      if (!existsSync(filePath)) {
        res.writeHead(404);
        res.end(`Not found: ${urlPath}`);
        return;
      }
      const ext = extname(filePath);
      const st = statSync(filePath);
      res.writeHead(200, {
        "Content-Type": MIME[ext] || "application/octet-stream",
        "Content-Length": String(st.size),
      });
      createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolveServer({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function assert(cond, msg) {
  if (!cond) throw new Error(`QA ASSERT FAILED: ${msg}`);
}

const { server, baseUrl } = await startStaticServer();
let browser;

const report = {
  timestampUtc: new Date().toISOString(),
  baseUrl,
  routes: {},
  zeroPreload: {},
  mobileDrawer: null,
  themeToggle: null,
  chatE2E: null,
  securityTest: null,
  playgroundE2E: null,
  externalRequests: [],
  consoleErrors: [],
  pageErrors: [],
  status: "RUNNING",
};

try {
  browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();

  let artifactRequests = [];
  page.on("request", (req) => {
    const u = req.url();
    if (u.startsWith("http://") || u.startsWith("https://")) {
      if (!u.startsWith(baseUrl)) {
        report.externalRequests.push(u);
      }
    }
    if (u.includes("/artifacts/")) {
      artifactRequests.push(u);
    }
  });
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      report.consoleErrors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => {
    report.pageErrors.push(err.message);
  });
  report.notFoundUrls = [];
  page.on("response", (res) => {
    if (res.status() === 404) {
      report.notFoundUrls.push(res.url());
    }
  });

  // 1. Check all 7 routes at desktop (1440x900) and mobile (390x844) + zero preload.
  for (const route of ROUTES) {
    artifactRequests = [];
    await page.setViewportSize({ width: 1440, height: 900 });
    const resp = await page.goto(`${baseUrl}${route}`, { waitUntil: "networkidle" });
    assert(resp && resp.status() === 200, `${route} HTTP status !== 200`);
    const bodyLen = await page.evaluate(() => document.body.innerText.trim().length);
    assert(bodyLen > 40, `${route} empty body text (${bodyLen})`);
    const desktopOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    assert(desktopOverflow <= 1, `${route} desktop horizontal overflow: ${desktopOverflow}px`);

    if (route === "/" || route === "/playground/" || route === "/benchmarks/") {
      report.zeroPreload[route] = artifactRequests.length;
      assert(
        artifactRequests.length === 0,
        `${route} preloaded ${artifactRequests.length} artifact(s)!`,
      );
    }

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(120);
    const mobileOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    assert(mobileOverflow <= 1, `${route} mobile horizontal overflow: ${mobileOverflow}px`);

    report.routes[route] = {
      status: resp.status(),
      bodyChars: bodyLen,
      desktopOverflowPx: desktopOverflow,
      mobileOverflowPx: mobileOverflow,
    };
  }

  // 2. Mobile drawer open/close test on /
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" });
  await page.getByLabel("Open navigation menu").click();
  await page.waitForSelector("aside >> text=NEXUS", { timeout: 3000 });
  await page.getByLabel("Close drawer").click();
  report.mobileDrawer = "PASS";

  // 3. Theme toggle test on desktop
  await page.setViewportSize({ width: 1440, height: 900 });
  const initialTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.getByLabel(/Switch to .* theme/).click();
  const toggledTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  assert(initialTheme !== toggledTheme, "Theme did not toggle");
  await page.getByLabel(/Switch to .* theme/).click();
  report.themeToggle = { initialTheme, toggledTheme };

  // 4. Explicit Load NEXUS + SHA-256 verification on /
  artifactRequests = [];
  await page.getByRole("button", { name: "Load NEXUS" }).first().click();
  await page.waitForFunction(
    () =>
      document.querySelector('[data-testid="header-model-status"]')?.textContent?.includes("Ready · KV"),
    null,
    { timeout: 60000 },
  );
  const loadArtifacts = [...artifactRequests];
  assert(
    loadArtifacts.some((u) => u.endsWith("/artifacts/model_kv_fp32_exp.onnx")),
    "KV model was not fetched on Load NEXUS",
  );
  assert(
    loadArtifacts.some((u) => u.endsWith("/artifacts/tokenizer.json")),
    "Tokenizer was not fetched on Load NEXUS",
  );

  // 5. Chat E2E: turn 1 & turn 2 identical prompt -> verify single-turn isolation!
  await page.getByLabel("Max response length").selectOption("64");
  const composer = page.getByLabel("Message prompt");
  await composer.fill("What is photosynthesis?");
  await page.getByRole("button", { name: "Send" }).click();
  await page.waitForSelector("button:has-text('Regenerate')", { timeout: 45000 });
  const turn1Text = await page.evaluate(() => {
    const articles = document.querySelectorAll("article .nexus-prose");
    return articles[articles.length - 1]?.textContent?.trim() || "";
  });
  assert(turn1Text.length > 0, "Turn 1 output was empty");

  // Turn 2 with identical question in same conversation (greedy T=0.0, rep=1.12 MUST match turn 1!)
  await composer.fill("What is photosynthesis?");
  await page.getByRole("button", { name: "Send" }).click();
  await page.waitForFunction(
    () =>
      document.querySelectorAll("article .nexus-prose").length === 2 &&
      !document.body.innerText.includes("Generating ("),
    null,
    { timeout: 45000 },
  );
  const turn2Text = await page.evaluate(() => {
    const articles = document.querySelectorAll("article .nexus-prose");
    return articles[articles.length - 1]?.textContent?.trim() || "";
  });
  assert(
    turn1Text === turn2Text,
    `Single-turn isolation failed:\nT1=${turn1Text.slice(0, 120)}\nT2=${turn2Text.slice(0, 120)}`,
  );

  // 6. Cancel mid-generation test (Long 192)
  await page.getByLabel("Max response length").selectOption("192");
  await composer.fill("Explain the water cycle in detail.");
  await page.getByRole("button", { name: "Send" }).click();
  await page.waitForSelector("button:has-text('Stop')", { timeout: 10000 });
  await page.waitForTimeout(250);
  await page.getByRole("button", { name: "Stop" }).click();
  await page.waitForFunction(
    () =>
      !Array.from(document.querySelectorAll("button")).some((b) =>
        b.textContent?.trim() === "Stop",
      ),
    null,
    { timeout: 10000 },
  );
  // Wait for message list to stabilize with cancelled badge.
  await page.waitForTimeout(400);
  const sawCancelled = await page.evaluate(() => document.body.innerText.includes("cancelled"));

  // 7. Reload page -> verify IndexedDB persistence
  await page.reload({ waitUntil: "networkidle" });
  const persistedCount = await page.evaluate(
    () => document.querySelectorAll("article .nexus-prose").length,
  );
  assert(persistedCount >= 2, `IndexedDB persistence failed: saw ${persistedCount} assistant msgs`);

  // 8. Re-load model (from Cache API -> 0 network error), navigate client-side to /playground/
  await page.getByRole("button", { name: "Load NEXUS" }).first().click();
  await page.waitForFunction(
    () =>
      document.querySelector('[data-testid="header-model-status"]')?.textContent?.includes("Ready · KV"),
    null,
    { timeout: 30000 },
  );
  artifactRequests = [];
  await page.locator("header nav a", { hasText: "Playground" }).click();
  await page.waitForURL("**/playground/", { timeout: 10000 });
  await page.waitForTimeout(300);
  const playgroundReady = await page.evaluate(() =>
    document.querySelector('[data-testid="header-model-status"]')?.textContent?.includes("Ready · KV"),
  );
  assert(playgroundReady, "Singleton worker did not stay READY across client-side navigation");
  assert(artifactRequests.length === 0, "Playground re-downloaded artifacts!");

  // 9. Run Playground prompt (32 tokens? Slider min may be higher; fill/check button).
  await page.getByRole("button", { name: /Run Prompt/i }).click();
  await page.waitForFunction(
    () => {
      const txt = document.body.innerText;
      return /\beos\b|\bmax_tokens\b/.test(txt);
    },
    null,
    { timeout: 45000 },
  );
  report.playgroundE2E = { sharedSingletonReady: playgroundReady, extraArtifactRequests: 0 };

  // 10. XSS & Remote Markdown image block test via SafeMarkdown rendered from IndexedDB
  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" });
  const extBefore = report.externalRequests.length;
  await page.evaluate(async () => {
    const db = await new Promise((res, rej) => {
      const r = indexedDB.open("nexus_gen0_chats_v1", 1);
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    });
    const tx = db.transaction(["conversations", "messages"], "readwrite");
    const convId = "sec_test_conv";
    tx.objectStore("conversations").put({
      id: convId,
      title: "Security Smoke",
      createdAt: Date.now() + 100000,
      updatedAt: Date.now() + 100000,
    });
    tx.objectStore("messages").put({
      id: "sec_test_msg",
      conversationId: convId,
      role: "assistant",
      content:
        'Test ![pixel](https://example.com/pixel.png) <script>window.__xss=1</script> [bad](javascript:alert(1)) [ok](https://example.org)',
      createdAt: Date.now() + 100000,
      stopReason: "eos",
    });
    await new Promise((res, rej) => {
      tx.oncomplete = () => res();
      tx.onerror = () => rej(tx.error);
    });
    db.close();
  });
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForTimeout(300);
  const sec = await page.evaluate(() => {
    const text = document.body.innerText;
    const imgs = document.querySelectorAll("article img").length;
    const badLinks = Array.from(document.querySelectorAll("a")).filter((a) =>
      (a.getAttribute("href") || "").toLowerCase().startsWith("javascript:"),
    ).length;
    return {
      xssExecuted: window.__xss === 1,
      renderedImgs: imgs,
      badLinks,
      hasDisabledPlaceholder: text.includes("[Image disabled: pixel]"),
    };
  });
  const extAfter = report.externalRequests.length;
  assert(!sec.xssExecuted, "XSS script executed!");
  assert(sec.renderedImgs === 0, "Remote Markdown image rendered <img>!");
  assert(sec.badLinks === 0, "javascript: link allowed!");
  assert(sec.hasDisabledPlaceholder, "Disabled image placeholder missing!");
  assert(extAfter === extBefore, `Unexpected external request: ${report.externalRequests.slice(extBefore)}`);
  report.securityTest = { ...sec, externalRequestsDuringSecTest: extAfter - extBefore };

  // Clear history via UI button (auto-accept confirm)
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: /Clear history/i }).click();
  await page.waitForTimeout(300);

  report.chatE2E = {
    loadArtifacts: loadArtifacts.map((u) => u.replace(baseUrl, "")),
    turn1Chars: turn1Text.length,
    singleTurnExactMatch: turn1Text === turn2Text,
    sawCancelled,
    persistedAssistantMsgsAfterReload: persistedCount,
  };

  assert(report.externalRequests.length === 0, `External requests detected: ${report.externalRequests}`);
  assert(report.pageErrors.length === 0, `Uncaught page errors: ${report.pageErrors}`);
  assert(report.consoleErrors.length === 0, `Console errors: ${report.consoleErrors}`);

  report.status = "PASS";
} catch (err) {
  report.status = "FAIL";
  report.error = err instanceof Error ? err.message : String(err);
  throw err;
} finally {
  mkdirSync(dirname(OUT_REPORT), { recursive: true });
  writeFileSync(OUT_REPORT, JSON.stringify(report, null, 2), "utf8");
  if (browser) await browser.close();
  server.close();
}

console.log(JSON.stringify(report, null, 2));
