import { cpSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { build } from "esbuild";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const pubDir = resolve(root, "public");
const ortDir = resolve(pubDir, "ort");
const ortDist = resolve(root, "node_modules/onnxruntime-web/dist");

mkdirSync(ortDir, { recursive: true });

// Bundle canonical Phase 2C worker directly without rewriting or duplicating inference code.
await build({
  entryPoints: [resolve(root, "src/inference/worker.ts")],
  bundle: true,
  format: "esm",
  target: "es2022",
  outfile: resolve(pubDir, "worker.js"),
  platform: "browser",
  logLevel: "info",
});

// Copy only single-threaded SIMD WASM assets (< 25 MiB Cloudflare Pages cap).
for (const file of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  cpSync(resolve(ortDist, file), resolve(ortDir, file));
}

console.log("Canonical Phase 2C worker and SIMD WASM assets copied to web/public/");
