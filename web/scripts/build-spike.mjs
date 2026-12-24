import { cpSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { build } from "esbuild";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const outDir = resolve(root, "dist");
const ortDist = resolve(root, "node_modules/onnxruntime-web/dist");

rmSync(outDir, { recursive: true, force: true });
mkdirSync(resolve(outDir, "ort"), { recursive: true });

// Bundle dedicated Web Worker (single-threaded SIMD WASM baseline).
await build({
  entryPoints: [resolve(root, "src/inference/worker.ts")],
  bundle: true,
  format: "esm",
  target: "es2022",
  outfile: resolve(outDir, "worker.js"),
  platform: "browser",
  logLevel: "info",
});

// Copy only the WASM/MJS files needed for single-threaded SIMD WASM.
cpSync(resolve(root, "spike/index.html"), resolve(outDir, "index.html"));
for (const file of [
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]) {
  try {
    cpSync(resolve(ortDist, file), resolve(outDir, "ort", file));
  } catch {
    // Ignore optional variants absent in this ORT version.
  }
}
console.log("Phase 2 spike built to", outDir);
