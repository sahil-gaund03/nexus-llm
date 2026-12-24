/**
 * Browser-local IndexedDB persistence for conversation display history.
 * IndexedDB storage is subject to browser support, quotas, clearing, eviction,
 * and shared-device profile access. Prior messages are NEVER injected into Gen-0 prompts.
 */

export interface StoredMessage {
  id: string;
  conversationId: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  stopReason?: "eos" | "max_tokens" | "cancelled" | "error";
  generatedTokens?: number;
  promptTokens?: number;
  ttftMs?: number | null;
  totalMs?: number;
  tokensPerSec?: number | null;
  engineMode?: "kv" | "stateless";
}

export interface StoredConversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
}

const DB_NAME = "nexus_gen0_chats_v1";
const DB_VERSION = 1;
const CONV_STORE = "conversations";
const MSG_STORE = "messages";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB is unavailable in this browser context."));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(CONV_STORE)) {
        const c = db.createObjectStore(CONV_STORE, { keyPath: "id" });
        c.createIndex("updatedAt", "updatedAt");
      }
      if (!db.objectStoreNames.contains(MSG_STORE)) {
        const m = db.createObjectStore(MSG_STORE, { keyPath: "id" });
        m.createIndex("conversationId", "conversationId");
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open IndexedDB."));
  });
}

function makeId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

export async function listConversations(): Promise<StoredConversation[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(CONV_STORE, "readonly");
    const req = tx.objectStore(CONV_STORE).getAll();
    req.onsuccess = () => {
      const rows = (req.result as StoredConversation[]).sort((a, b) => b.updatedAt - a.updatedAt);
      resolve(rows);
    };
    req.onerror = () => reject(req.error);
    tx.oncomplete = () => db.close();
  });
}

export async function createConversation(title = "New conversation"): Promise<StoredConversation> {
  const db = await openDb();
  const now = Date.now();
  const conv: StoredConversation = { id: makeId("conv"), title, createdAt: now, updatedAt: now };
  return new Promise((resolve, reject) => {
    const tx = db.transaction(CONV_STORE, "readwrite");
    tx.objectStore(CONV_STORE).put(conv);
    tx.oncomplete = () => {
      db.close();
      resolve(conv);
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function renameConversation(id: string, title: string): Promise<void> {
  const clean = title.trim().slice(0, 80) || "Untitled conversation";
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(CONV_STORE, "readwrite");
    const store = tx.objectStore(CONV_STORE);
    const getReq = store.get(id);
    getReq.onsuccess = () => {
      const existing = getReq.result as StoredConversation | undefined;
      if (existing) {
        store.put({ ...existing, title: clean, updatedAt: Date.now() });
      }
    };
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function listMessages(conversationId: string): Promise<StoredMessage[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MSG_STORE, "readonly");
    const idx = tx.objectStore(MSG_STORE).index("conversationId");
    const req = idx.getAll(IDBKeyRange.only(conversationId));
    req.onsuccess = () => {
      const rows = (req.result as StoredMessage[]).sort((a, b) => a.createdAt - b.createdAt);
      resolve(rows);
    };
    req.onerror = () => reject(req.error);
    tx.oncomplete = () => db.close();
  });
}

export async function addMessage(
  msg: Omit<StoredMessage, "id" | "createdAt"> & { id?: string; createdAt?: number },
): Promise<StoredMessage> {
  const db = await openDb();
  const full: StoredMessage = {
    ...msg,
    id: msg.id ?? makeId("msg"),
    createdAt: msg.createdAt ?? Date.now(),
  };
  return new Promise((resolve, reject) => {
    const tx = db.transaction([MSG_STORE, CONV_STORE], "readwrite");
    tx.objectStore(MSG_STORE).put(full);
    const cStore = tx.objectStore(CONV_STORE);
    const getReq = cStore.get(full.conversationId);
    getReq.onsuccess = () => {
      const existing = getReq.result as StoredConversation | undefined;
      if (existing) {
        cStore.put({ ...existing, updatedAt: full.createdAt });
      }
    };
    tx.oncomplete = () => {
      db.close();
      resolve(full);
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function deleteConversation(id: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([CONV_STORE, MSG_STORE], "readwrite");
    tx.objectStore(CONV_STORE).delete(id);
    const mStore = tx.objectStore(MSG_STORE);
    const idx = mStore.index("conversationId");
    const curReq = idx.openKeyCursor(IDBKeyRange.only(id));
    curReq.onsuccess = () => {
      const cur = curReq.result;
      if (cur) {
        mStore.delete(cur.primaryKey);
        cur.continue();
      }
    };
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function deleteMessage(id: string): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(MSG_STORE, "readwrite");
    tx.objectStore(MSG_STORE).delete(id);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => reject(tx.error);
  });
}

export async function clearAllConversations(): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction([CONV_STORE, MSG_STORE], "readwrite");
    tx.objectStore(CONV_STORE).clear();
    tx.objectStore(MSG_STORE).clear();
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => reject(tx.error);
  });
}

export function triggerLocalDownload(filename: string, content: string, mimeType: string): void {
  const safeName = filename.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 80) || "nexus_chat.txt";
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = safeName;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function formatConversationMarkdown(
  conv: StoredConversation,
  messages: StoredMessage[],
): string {
  const lines = [
    `# ${conv.title}`,
    "",
    "_Exported locally from NEXUS Gen-0 v0.1 (experimental client-side 17.46M SLM)._",
    "",
  ];
  for (const m of messages) {
    lines.push(`## ${m.role === "user" ? "User" : "NEXUS (experimental)"}`, "", m.content, "");
  }
  return lines.join("\n");
}
