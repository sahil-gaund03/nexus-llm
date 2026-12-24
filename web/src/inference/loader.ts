/**
 * Explicit 7-state model loading FSM with Cache API persistence and mandatory
 * WebCrypto SHA-256 verification against trusted app-pinned digests before ORT init.
 */

import type { ArtifactEntry } from "../config/releaseArtifacts.ts";

export type LoadState =
  | "NOT_LOADED"
  | "CHECKING_DEVICE"
  | "DOWNLOADING"
  | "VERIFYING"
  | "INITIALIZING"
  | "READY"
  | "ERROR";

export interface LoadStatusUpdate {
  state: LoadState;
  detail: string;
  artifactKey?: string;
  cacheHit?: boolean;
  receivedBytes?: number;
  totalBytes?: number | null;
  elapsedMs?: number;
}

export interface LoadedArtifact {
  entry: ArtifactEntry;
  bytes: Uint8Array;
  sha256: string;
  cacheHit: boolean;
  downloadMs: number;
  verifyMs: number;
}

export function bytesToHex(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  // Pass a standalone ArrayBuffer copy so SharedArrayBuffer views are rejected cleanly by WebCrypto.
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
  return bytesToHex(digest);
}

async function openArtifactCache(cacheName: string): Promise<Cache | null> {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(cacheName);
  } catch {
    return null;
  }
}

export async function clearArtifactCache(cacheName: string): Promise<void> {
  if (typeof caches === "undefined") return;
  try {
    await caches.delete(cacheName);
  } catch {
    // Ignore storage quota/eviction errors during cleanup.
  }
}

async function fetchWithProgress(
  url: string,
  entry: ArtifactEntry,
  signal: AbortSignal,
  onProgress: (received: number, total: number | null) => void,
): Promise<Uint8Array> {
  const res = await fetch(url, { signal, cache: "no-store" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} downloading ${entry.filename}`);
  }
  const lenHeader = res.headers.get("content-length");
  const totalBytes = lenHeader ? Number.parseInt(lenHeader, 10) : null;
  if (!res.body) {
    const arr = new Uint8Array(await res.arrayBuffer());
    onProgress(arr.byteLength, Number.isFinite(totalBytes) ? totalBytes : null);
    return arr;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  try {
    while (true) {
      if (signal.aborted) {
        await reader.cancel();
        throw new DOMException("Download aborted", "AbortError");
      }
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      onProgress(received, Number.isFinite(totalBytes) ? totalBytes : null);
    }
  } finally {
    reader.releaseLock();
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

export async function loadAndVerifyArtifact(options: {
  url: string;
  entry: ArtifactEntry;
  cacheName: string;
  signal: AbortSignal;
  onStatus: (update: LoadStatusUpdate) => void;
}): Promise<LoadedArtifact> {
  const { url, entry, cacheName, signal, onStatus } = options;
  const cache = await openArtifactCache(cacheName);
  const cacheKey = `${cacheName}/${entry.filename}`;
  let bytes: Uint8Array | null = null;
  let cacheHit = false;
  let downloadMs = 0;

  if (cache) {
    try {
      const hit = await cache.match(cacheKey);
      if (hit) {
        bytes = new Uint8Array(await hit.arrayBuffer());
        cacheHit = true;
      }
    } catch {
      bytes = null;
      cacheHit = false;
    }
  }

  if (!bytes) {
    const dlStart = performance.now();
    onStatus({
      state: "DOWNLOADING",
      detail: `Downloading ${entry.filename}...`,
      artifactKey: entry.key,
      cacheHit: false,
      receivedBytes: 0,
      totalBytes: null,
    });
    bytes = await fetchWithProgress(url, entry, signal, (received, total) => {
      onStatus({
        state: "DOWNLOADING",
        detail: `Downloading ${entry.filename}`,
        artifactKey: entry.key,
        cacheHit: false,
        receivedBytes: received,
        totalBytes: total,
      });
    });
    downloadMs = performance.now() - dlStart;
  }

  if (signal.aborted) {
    throw new DOMException("Load aborted before verification", "AbortError");
  }

  const verifyStart = performance.now();
  onStatus({
    state: "VERIFYING",
    detail: `Verifying SHA-256 of ${entry.filename}${cacheHit ? " (cache)" : ""}...`,
    artifactKey: entry.key,
    cacheHit,
  });
  const actualSha = await sha256Hex(bytes);
  const verifyMs = performance.now() - verifyStart;

  if (actualSha !== entry.expectedSha256.toLowerCase()) {
    if (cache) {
      await cache.delete(cacheKey).catch(() => undefined);
    }
    throw new Error(
      `SHA-256 mismatch for ${entry.filename}: expected ${entry.expectedSha256}, got ${actualSha}`,
    );
  }

  if (!cacheHit && cache) {
    try {
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await cache.put(
        cacheKey,
        new Response(copy.buffer, {
          headers: { "content-type": "application/octet-stream" },
        }),
      );
    } catch {
      // Cache quota or eviction failure must not break verified in-memory load.
    }
  }

  return { entry, bytes, sha256: actualSha, cacheHit, downloadMs, verifyMs };
}
