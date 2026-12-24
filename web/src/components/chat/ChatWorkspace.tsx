"use client";

import {
  ArrowUp,
  Check,
  Copy,
  Download,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  RotateCcw,
  Square,
  Trash2,
} from "lucide-react";
import Link from "next/link";
import React, { useCallback, useEffect, useRef, useState } from "react";

import {
  addMessage,
  clearAllConversations,
  createConversation,
  deleteConversation,
  deleteMessage,
  formatConversationMarkdown,
  listConversations,
  listMessages,
  renameConversation,
  triggerLocalDownload,
  type StoredConversation,
  type StoredMessage,
} from "../../storage/chatDb.ts";
import { useNexus } from "../providers/NexusProvider.tsx";
import { ModelStatusBanner } from "../shared/ModelStatusBanner.tsx";
import { SafeMarkdown } from "../shared/SafeMarkdown.tsx";

const SUGGESTED_QUESTIONS = [
  "What is photosynthesis?",
  "What is a prime number?",
  "Explain the difference between RAM and storage.",
  "Explain the water cycle.",
];

const LENGTH_OPTIONS = [64, 128, 192] as const;

// Validation baseline (not locked as a verified accuracy-optimal profile).
const DEFAULT_CHAT_SAMPLING = {
  temperature: 0.0,
  topK: null,
  repetitionPenalty: 1.12,
  penaltyScope: "generated" as const,
};

function makeTitle(text: string): string {
  const clean = text.trim().replace(/\s+/g, " ");
  return clean.length > 36 ? `${clean.slice(0, 36)}…` : clean || "New conversation";
}

export function ChatWorkspace() {
  const {
    loadState,
    artifactSourceReady,
    isGenerating,
    loadModel,
    generateSingleTurn,
    stopGeneration,
  } = useNexus();

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [conversations, setConversations] = useState<StoredConversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<StoredMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [maxNewTokens, setMaxNewTokens] = useState<number>(128);
  const [streamingText, setStreamingText] = useState("");
  const [streamTokens, setStreamTokens] = useState(0);
  const [uiError, setUiError] = useState<string | null>(null);
  const [unreadyNotice, setUnreadyNotice] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [storageReady, setStorageReady] = useState(true);

  const endRef = useRef<HTMLDivElement | null>(null);
  const draftInputRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const saved = window.localStorage.getItem("nexus_sidebar_open");
    if (saved === "0") setSidebarOpen(false);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setSidebarOpen((prev) => {
          window.localStorage.setItem("nexus_sidebar_open", prev ? "0" : "1");
          return !prev;
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const refreshConversations = useCallback(async (selectId?: string | null) => {
    try {
      const list = await listConversations();
      setConversations(list);
      setStorageReady(true);
      const target = selectId !== undefined ? selectId : list[0]?.id ?? null;
      setActiveConvId(target);
      if (target) {
        const msgs = await listMessages(target);
        setMessages(msgs);
      } else {
        setMessages([]);
      }
    } catch {
      setStorageReady(false);
    }
  }, []);

  useEffect(() => {
    void refreshConversations();
  }, [refreshConversations]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingText]);

  const handleToggleSidebar = () => {
    setSidebarOpen((prev) => {
      window.localStorage.setItem("nexus_sidebar_open", prev ? "0" : "1");
      return !prev;
    });
  };

  const handleSelectConversation = async (id: string) => {
    if (isGenerating) return;
    setActiveConvId(id);
    setUiError(null);
    try {
      const msgs = await listMessages(id);
      setMessages(msgs);
    } catch {
      setUiError("Could not read local conversation from browser storage.");
    }
  };

  const handleNewChat = () => {
    if (isGenerating) return;
    setUiError(null);
    setUnreadyNotice(false);
    setActiveConvId(null);
    setMessages([]);
    draftInputRef.current?.focus();
  };

  const handleRenameSubmit = async (id: string) => {
    if (!renameValue.trim()) {
      setRenamingId(null);
      return;
    }
    try {
      await renameConversation(id, renameValue);
      setRenamingId(null);
      await refreshConversations(activeConvId);
    } catch {
      setUiError("Failed to rename conversation.");
    }
  };

  const handleDeleteConversation = async (id: string) => {
    if (isGenerating) return;
    try {
      await deleteConversation(id);
      const nextId = activeConvId === id ? null : activeConvId;
      await refreshConversations(nextId);
    } catch {
      setUiError("Failed to delete conversation.");
    }
  };

  const handleClearAll = async () => {
    if (isGenerating) return;
    if (!window.confirm("Clear all locally stored conversations from this browser?")) return;
    try {
      await clearAllConversations();
      setConversations([]);
      setActiveConvId(null);
      setMessages([]);
      setUiError(null);
    } catch {
      setUiError("Failed to clear local history.");
    }
  };

  const handleExport = (format: "json" | "md") => {
    const conv = conversations.find((c) => c.id === activeConvId);
    if (!conv || messages.length === 0) return;
    if (format === "json") {
      triggerLocalDownload(
        `${conv.title}.json`,
        JSON.stringify({ conversation: conv, messages }, null, 2),
        "application/json",
      );
    } else {
      triggerLocalDownload(
        `${conv.title}.md`,
        formatConversationMarkdown(conv, messages),
        "text/markdown",
      );
    }
  };

  const runPrompt = async (rawQuestion: string, existingConvId: string | null) => {
    const q = rawQuestion.trim();
    if (!q) return;
    if (loadState !== "READY") {
      setUnreadyNotice(true);
      return;
    }
    if (isGenerating) return;

    setUiError(null);
    setUnreadyNotice(false);
    setDraft("");
    setStreamingText("");
    setStreamTokens(0);

    let convId = existingConvId;
    try {
      if (!convId) {
        const created = await createConversation(makeTitle(q));
        convId = created.id;
        setActiveConvId(convId);
        setConversations((prev) => [created, ...prev]);
      }
      const userMsg = await addMessage({
        conversationId: convId,
        role: "user",
        content: q,
      });
      setMessages((prev) => [...prev, userMsg]);
    } catch {
      setStorageReady(false);
    }

    try {
      // Single-turn invariant: only current question is sent (prior turns are display-only).
      const res = await generateSingleTurn(q, maxNewTokens, DEFAULT_CHAT_SAMPLING, {
        onToken: (p) => {
          setStreamingText(p.text);
          setStreamTokens(p.tokens);
        },
      });
      setStreamingText("");
      setStreamTokens(0);
      if (convId) {
        try {
          const assistantMsg = await addMessage({
            conversationId: convId,
            role: "assistant",
            content: res.text || "(Empty output)",
            stopReason: res.stopReason,
            generatedTokens: res.generatedIds.length,
            promptTokens: res.promptIds.length,
            ttftMs: res.ttftMs,
            totalMs: res.totalMs,
            tokensPerSec: res.tokensPerSec,
            engineMode: res.engineMode,
          });
          setMessages((prev) => [...prev, assistantMsg]);
          await refreshConversations(convId);
        } catch {
          setMessages((prev) => [
            ...prev,
            {
              id: `mem_${Date.now()}`,
              conversationId: convId ?? "mem",
              role: "assistant",
              content: res.text || "(Empty output)",
              createdAt: Date.now(),
              stopReason: res.stopReason,
              generatedTokens: res.generatedIds.length,
              promptTokens: res.promptIds.length,
              ttftMs: res.ttftMs,
              totalMs: res.totalMs,
              tokensPerSec: res.tokensPerSec,
              engineMode: res.engineMode,
            },
          ]);
        }
      }
    } catch (err) {
      setStreamingText("");
      setStreamTokens(0);
      const message = err instanceof Error ? err.message : String(err);
      setUiError(message);
      if (convId) {
        try {
          const errMsg = await addMessage({
            conversationId: convId,
            role: "assistant",
            content: `Generation failed: ${message}`,
            stopReason: "error",
          });
          setMessages((prev) => [...prev, errMsg]);
        } catch {
          // Ignore storage error while recording error state.
        }
      }
    }
  };

  const handleRegenerate = async () => {
    if (isGenerating || messages.length === 0) return;
    const last = messages[messages.length - 1];
    const lastUser = [...messages].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    if (last.role === "assistant") {
      try {
        await deleteMessage(last.id);
        setMessages((prev) => prev.filter((m) => m.id !== last.id));
      } catch {
        // Proceed even if delete fails.
      }
    }
    await runPrompt(lastUser.content, activeConvId);
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      setUiError("Clipboard copy failed in this browser context.");
    }
  };

  const lastMessage = messages[messages.length - 1];
  const hasThread = messages.length > 0 || isGenerating;

  return (
    <div className="flex h-[calc(100dvh-48px)] w-full overflow-hidden">
      {/* Minimal Collapsible Desktop Sidebar */}
      <aside
        className={`${sidebarOpen ? "hidden w-[248px] lg:flex" : "hidden"} shrink-0 flex-col justify-between border-r p-3`}
        style={{
          backgroundColor: "var(--bg-sidebar)",
          borderColor: "var(--border)",
        }}
        aria-label="Conversation history"
      >
        <div className="flex min-h-0 flex-1 flex-col">
          <div className="mb-4 flex items-center justify-between gap-1">
            <button
              type="button"
              onClick={handleNewChat}
              disabled={isGenerating}
              className="flex flex-1 items-center gap-2 rounded-md px-2 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
              style={{ color: "var(--ink-primary)" }}
            >
              <Plus className="h-4 w-4" strokeWidth={1.75} /> New chat
            </button>
            <button
              type="button"
              onClick={handleToggleSidebar}
              aria-label="Collapse sidebar"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md transition-colors hover:bg-[var(--bg-hover)]"
              style={{ color: "var(--ink-muted)" }}
            >
              <PanelLeftClose className="h-4 w-4" strokeWidth={1.75} />
            </button>
          </div>

          <div
            className="mb-1 px-2 text-[12px]"
            style={{ color: "var(--ink-muted)" }}
          >
            History
          </div>
          <div className="min-h-0 flex-1 space-y-0.5 overflow-y-auto">
            {conversations.length === 0 ? (
              <div className="px-2 py-3 text-[12px]" style={{ color: "var(--ink-muted)" }}>
                No conversations yet
              </div>
            ) : (
              conversations.map((conv) => {
                const active = conv.id === activeConvId;
                return (
                  <div
                    key={conv.id}
                    className="group flex items-center justify-between gap-1 rounded-md px-2 py-1.5 text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
                    style={{
                      backgroundColor: active ? "var(--bg-hover)" : "transparent",
                      color: active ? "var(--ink-primary)" : "var(--ink-secondary)",
                    }}
                  >
                    {renamingId === conv.id ? (
                      <form
                        className="flex-1"
                        onSubmit={(e) => {
                          e.preventDefault();
                          void handleRenameSubmit(conv.id);
                        }}
                      >
                        <input
                          autoFocus
                          value={renameValue}
                          onChange={(e) => setRenameValue(e.target.value)}
                          onBlur={() => void handleRenameSubmit(conv.id)}
                          className="w-full rounded border bg-transparent px-1.5 py-0.5 text-[13px]"
                          style={{ borderColor: "var(--border-strong)" }}
                        />
                      </form>
                    ) : (
                      <button
                        type="button"
                        onClick={() => void handleSelectConversation(conv.id)}
                        className="min-w-0 flex-1 truncate text-left"
                        title={conv.title}
                      >
                        {conv.title}
                      </button>
                    )}
                    {renamingId !== conv.id && (
                      <div className="flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
                        <button
                          type="button"
                          onClick={() => {
                            setRenamingId(conv.id);
                            setRenameValue(conv.title);
                          }}
                          aria-label={`Rename ${conv.title}`}
                          className="rounded p-1 hover:text-[var(--ink-primary)]"
                          style={{ color: "var(--ink-muted)" }}
                        >
                          <Pencil className="h-3 w-3" strokeWidth={1.75} />
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleDeleteConversation(conv.id)}
                          aria-label={`Delete ${conv.title}`}
                          className="rounded p-1 hover:text-[var(--ink-primary)]"
                          style={{ color: "var(--ink-muted)" }}
                        >
                          <Trash2 className="h-3 w-3" strokeWidth={1.75} />
                        </button>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>

        <div className="mt-3 space-y-2 border-t pt-3 text-[12px]" style={{ borderColor: "var(--border)" }}>
          {activeConvId && messages.length > 0 && (
            <div className="flex items-center gap-3 px-2" style={{ color: "var(--ink-secondary)" }}>
              <button
                type="button"
                onClick={() => handleExport("md")}
                className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)]"
              >
                <Download className="h-3 w-3" strokeWidth={1.75} /> Export .md
              </button>
              <button
                type="button"
                onClick={() => handleExport("json")}
                className="hover:text-[var(--ink-primary)]"
              >
                .json
              </button>
            </div>
          )}
          {conversations.length > 0 && (
            <button
              type="button"
              onClick={() => void handleClearAll()}
              disabled={isGenerating}
              className="flex w-full items-center gap-1.5 rounded-md px-2 py-1 text-left transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
              style={{ color: "var(--ink-muted)" }}
            >
              Clear history
            </button>
          )}
          {!storageReady && (
            <p className="px-2 text-[11px]" style={{ color: "var(--status-warn)" }}>
              Local storage unavailable.
            </p>
          )}
          <div className="flex items-center gap-3 px-2 pt-1" style={{ color: "var(--ink-muted)" }}>
            <Link href="/about/" className="transition-colors hover:text-[var(--ink-primary)]">
              About
            </Link>
            <Link
              href="/docs/#privacy"
              className="transition-colors hover:text-[var(--ink-primary)]"
            >
              Privacy
            </Link>
          </div>
        </div>
      </aside>

      {/* Main Conversation Column */}
      <section className="relative flex min-w-0 flex-1 flex-col">
        {!sidebarOpen && (
          <button
            type="button"
            onClick={handleToggleSidebar}
            aria-label="Expand sidebar"
            className="absolute left-3 top-3 z-10 hidden h-8 w-8 items-center justify-center rounded-md transition-colors hover:bg-[var(--bg-hover)] lg:inline-flex"
            style={{ color: "var(--ink-muted)" }}
          >
            <PanelLeftOpen className="h-4 w-4" strokeWidth={1.75} />
          </button>
        )}

        <div className="flex-1 overflow-y-auto px-4 sm:px-6">
          {!hasThread ? (
            <div className="mx-auto flex min-h-full w-full max-w-[560px] flex-col justify-center py-10">
              <div className="mb-8 text-center">
                <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.03em]">
                  NEXUS
                </h1>
                <p className="mt-2 text-[15px]" style={{ color: "var(--ink-primary)" }}>
                  An independently built experimental language model.
                </p>
                <p
                  className="mx-auto mt-1.5 max-w-[440px] text-[13px] leading-relaxed"
                  style={{ color: "var(--ink-secondary)" }}
                >
                  17.46M parameters running locally in your browser. Single-turn mode — responses
                  are experimental and may be inaccurate.
                </p>
              </div>

              <div
                className="mb-6 border-y py-3"
                style={{ borderColor: "var(--border)" }}
              >
                <ModelStatusBanner />
              </div>

              <div role="list" aria-label="Suggested questions">
                {SUGGESTED_QUESTIONS.map((q, idx) => (
                  <button
                    key={q}
                    type="button"
                    role="listitem"
                    onClick={() => {
                      setDraft(q);
                      if (loadState === "READY") {
                        void runPrompt(q, activeConvId);
                      } else {
                        draftInputRef.current?.focus();
                      }
                    }}
                    className={`flex w-full items-center justify-between px-1 py-2.5 text-left text-[14px] transition-colors hover:text-[var(--ink-primary)] ${
                      idx < SUGGESTED_QUESTIONS.length - 1 ? "border-b" : ""
                    }`}
                    style={{
                      borderColor: "var(--border)",
                      color: "var(--ink-secondary)",
                    }}
                  >
                    <span>{q}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto flex w-full max-w-[700px] flex-col gap-6 py-6">
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={handleNewChat}
                  disabled={isGenerating}
                  className="text-[12px] lg:hidden"
                  style={{ color: "var(--ink-secondary)" }}
                >
                  + New chat
                </button>
                <div className="flex-1">
                  <ModelStatusBanner compact />
                </div>
              </div>

              {messages.map((m) => (
                <article
                  key={m.id}
                  className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  {m.role === "user" ? (
                    <div
                      className="max-w-[82%] whitespace-pre-wrap break-words rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed"
                      style={{
                        backgroundColor: "var(--bg-surface)",
                        color: "var(--ink-primary)",
                      }}
                    >
                      {m.content}
                    </div>
                  ) : (
                    <div className="w-full">
                      <div
                        className="mb-1 flex items-center gap-2 text-[12px]"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        <span className="font-medium" style={{ color: "var(--ink-secondary)" }}>
                          NEXUS
                        </span>
                        {m.stopReason && m.stopReason !== "eos" && (
                          <span
                            style={{
                              color:
                                m.stopReason === "error"
                                  ? "var(--status-err)"
                                  : "var(--ink-muted)",
                            }}
                          >
                            {m.stopReason}
                          </span>
                        )}
                      </div>
                      <SafeMarkdown content={m.content} />
                      <div
                        className="mt-2 flex flex-wrap items-center gap-3 text-[12px]"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        <button
                          type="button"
                          onClick={() => void handleCopy(m.id, m.content)}
                          className="inline-flex items-center gap-1 transition-colors hover:text-[var(--ink-primary)]"
                        >
                          {copiedId === m.id ? (
                            <>
                              <Check className="h-3.5 w-3.5" strokeWidth={1.75} /> Copied
                            </>
                          ) : (
                            <>
                              <Copy className="h-3.5 w-3.5" strokeWidth={1.75} /> Copy
                            </>
                          )}
                        </button>
                        {lastMessage?.id === m.id && (
                          <button
                            type="button"
                            onClick={() => void handleRegenerate()}
                            disabled={isGenerating || loadState !== "READY"}
                            className="inline-flex items-center gap-1 transition-colors hover:text-[var(--ink-primary)] disabled:opacity-40"
                          >
                            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} /> Regenerate
                          </button>
                        )}
                        {m.generatedTokens !== undefined && (
                          <span className="tabular-nums">
                            {m.generatedTokens} tok
                            {m.tokensPerSec ? ` · ${m.tokensPerSec.toFixed(1)} tok/s` : ""}
                            {m.totalMs ? ` · ${(m.totalMs / 1000).toFixed(2)}s` : ""}
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </article>
              ))}

              {isGenerating && (
                <article className="flex justify-start">
                  <div className="w-full">
                    <div
                      className="mb-1 flex items-center gap-2 text-[12px] tabular-nums"
                      style={{ color: "var(--ink-muted)" }}
                    >
                      <span className="font-medium" style={{ color: "var(--ink-secondary)" }}>
                        NEXUS
                      </span>
                      <span>Generating ({streamTokens} tok)…</span>
                    </div>
                    <SafeMarkdown content={streamingText || "…"} />
                  </div>
                </article>
              )}

              <div ref={endRef} />
            </div>
          )}

          {uiError && (
            <div
              role="alert"
              className="mx-auto mb-3 max-w-[700px] text-[13px]"
              style={{ color: "var(--status-err)" }}
            >
              {uiError}
            </div>
          )}

          {unreadyNotice && loadState !== "READY" && (
            <div
              className="mx-auto mb-3 flex max-w-[700px] flex-wrap items-center justify-between gap-2 text-[13px]"
              style={{ color: "var(--ink-secondary)" }}
            >
              <span>
                {artifactSourceReady
                  ? "Load the model first to generate an answer. Your draft is preserved."
                  : "Model weights are awaiting release authorization. Your draft is preserved — no external LLM API is used."}
              </span>
              {artifactSourceReady && (
                <button
                  type="button"
                  onClick={() => {
                    setUnreadyNotice(false);
                    void loadModel().catch(() => undefined);
                  }}
                  className="font-medium underline underline-offset-2"
                  style={{ color: "var(--ink-primary)" }}
                >
                  Load NEXUS
                </button>
              )}
            </div>
          )}
        </div>

        {/* Sleek Restrained Composer */}
        <div className="shrink-0 px-4 pb-4 pt-2 sm:px-6">
          <form
            className="mx-auto max-w-[700px] rounded-2xl border px-3.5 py-2.5 transition-colors focus-within:border-[var(--border-strong)]"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border)",
            }}
            onSubmit={(e) => {
              e.preventDefault();
              void runPrompt(draft, activeConvId);
            }}
          >
            <textarea
              ref={draftInputRef}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void runPrompt(draft, activeConvId);
                }
              }}
              rows={2}
              maxLength={4000}
              placeholder={
                loadState === "READY"
                  ? "Ask a single-turn question…"
                  : "Write a question, then load NEXUS to run locally…"
              }
              aria-label="Message prompt"
              className="w-full resize-none bg-transparent py-0.5 text-[15px] leading-relaxed outline-none placeholder:text-[var(--ink-muted)]"
              style={{ color: "var(--ink-primary)" }}
            />
            <div className="mt-1.5 flex items-center justify-between gap-3">
              <div className="flex items-center gap-3 text-[12px]" style={{ color: "var(--ink-muted)" }}>
                <label className="inline-flex items-center gap-1.5">
                  <span className="sr-only">Max response length</span>
                  <select
                    value={maxNewTokens}
                    onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                    className="cursor-pointer rounded bg-transparent py-0.5 font-normal outline-none hover:text-[var(--ink-primary)]"
                    style={{ color: "var(--ink-secondary)" }}
                  >
                    {LENGTH_OPTIONS.map((v) => (
                      <option key={v} value={v} style={{ backgroundColor: "var(--bg-elevated)" }}>
                        Max {v} tokens
                      </option>
                    ))}
                  </select>
                </label>
                <span className="hidden tabular-nums sm:inline">
                  {512 - maxNewTokens} prompt budget
                </span>
              </div>

              {isGenerating ? (
                <button
                  type="button"
                  onClick={stopGeneration}
                  aria-label="Stop"
                  className="inline-flex h-8 items-center gap-1.5 rounded-full px-3 text-[12px] font-medium text-white"
                  style={{ backgroundColor: "var(--status-err)" }}
                >
                  <Square className="h-3 w-3 fill-current" /> Stop
                </button>
              ) : (
                <button
                  type="submit"
                  aria-label="Send"
                  disabled={!draft.trim()}
                  className="inline-flex h-8 w-8 items-center justify-center rounded-full transition-colors hover:bg-[var(--btn-primary-hover)] disabled:opacity-30"
                  style={{
                    backgroundColor: "var(--btn-primary-bg)",
                    color: "var(--btn-primary-fg)",
                  }}
                >
                  <ArrowUp className="h-4 w-4" strokeWidth={2} />
                </button>
              )}
            </div>
          </form>
        </div>
      </section>
    </div>
  );
}
