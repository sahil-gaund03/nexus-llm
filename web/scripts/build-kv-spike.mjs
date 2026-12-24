import { cpSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { build } from "esbuild";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const outDir = resolve(root, "dist/kv");
const ortDist = resolve(root, "node_modules/onnxruntime-web/dist");

rmSync(outDir, { recursive: true, force: true });
mkdirSync(resolve(outDir, "ort"), { recursive: true });

await build({
  entryPoints: [resolve(root, "src/inference/worker_kv_exp.ts")],
  bundle: true,
  format: "esm",
  target: "es2022",
  outfile: resolve(outDir, "worker_kv.js"),
  platform: "browser",
  logLevel: "info",
});

cpSync(resolve(root, "spike/index_kv.html"), resolve(outDir, "index.html"));
for (const file of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  cpSync(resolve(ortDist, file), resolve(outDir, "ort", file));
}
console.log("Phase 2B KV spike built to", outDir);
