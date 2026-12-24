"use client";

import { Menu, Moon, Sun, X } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import React, { useEffect, useState } from "react";

import { useNexus } from "../providers/NexusProvider.tsx";

const NAV_ITEMS = [
  { href: "/", label: "Chat" },
  { href: "/playground/", label: "Playground" },
  { href: "/research/", label: "Research" },
  { href: "/benchmarks/", label: "Benchmarks" },
  { href: "/architecture/", label: "Architecture" },
  { href: "/docs/", label: "Docs" },
];

function statusDotColor(state: string): string {
  if (state === "READY") return "var(--status-ok)";
  if (state === "ERROR") return "var(--status-err)";
  if (state === "NOT_LOADED") return "var(--ink-muted)";
  return "var(--status-warn)";
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { theme, toggleTheme, loadState, loadedMetrics } = useNexus();
  const [drawerOpen, setDrawerOpen] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const normPath = pathname?.endsWith("/") ? pathname : `${pathname}/`;
  const isChatRoute = normPath === "/";

  const statusLabel =
    loadState === "READY"
      ? loadedMetrics?.engineMode === "stateless"
        ? "Ready · Stateless"
        : "Ready · KV"
      : loadState === "NOT_LOADED"
        ? "Not loaded"
        : loadState === "ERROR"
          ? "Load failed"
          : loadState === "VERIFYING"
            ? "Verifying"
            : loadState === "INITIALIZING"
              ? "Initializing"
              : "Loading";

  return (
    <div
      className="flex min-h-[100dvh] flex-col"
      style={{ backgroundColor: "var(--bg-canvas)", color: "var(--ink-primary)" }}
    >
      <header
        className="sticky top-0 z-30 flex h-12 shrink-0 items-center justify-between gap-4 border-b px-4"
        style={{
          backgroundColor: "var(--bg-canvas)",
          borderColor: "var(--border)",
        }}
      >
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            aria-label="Open navigation menu"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md transition-colors hover:bg-[var(--bg-hover)] md:hidden"
            style={{ color: "var(--ink-secondary)" }}
          >
            <Menu className="h-[18px] w-[18px]" strokeWidth={1.75} />
          </button>
          <Link
            href="/"
            className="flex items-center gap-2 whitespace-nowrap text-[14px] font-semibold tracking-tight"
            style={{ color: "var(--ink-primary)" }}
          >
            <svg width="16" height="16" viewBox="0 0 32 32" aria-hidden="true">
              <rect
                width="32"
                height="32"
                rx="6"
                fill="currentColor"
              />
              <path
                d="M10 22.5V9.5h2.3l7.4 9.5V9.5H22v13h-2.3l-7.4-9.5v9.5H10z"
                fill="var(--bg-canvas)"
              />
            </svg>
            <span>NEXUS</span>
          </Link>
        </div>

        <nav aria-label="Primary" className="hidden h-full items-center gap-5 md:flex">
          {NAV_ITEMS.map((item) => {
            const active =
              item.href === "/" ? normPath === "/" : normPath.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className="relative flex h-full items-center text-[13px] transition-colors hover:text-[var(--ink-primary)]"
                style={{
                  color: active ? "var(--ink-primary)" : "var(--ink-secondary)",
                  fontWeight: active ? 500 : 400,
                }}
              >
                {item.label}
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 bottom-0 h-[1.5px]"
                    style={{ backgroundColor: "var(--ink-primary)" }}
                  />
                )}
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-3">
          <span
            className="inline-flex items-center gap-1.5 text-[12px]"
            style={{ color: "var(--ink-secondary)" }}
            data-testid="header-model-status"
          >
            <span
              className="inline-block h-1.5 w-1.5 rounded-full"
              style={{ backgroundColor: statusDotColor(loadState) }}
            />
            <span className="whitespace-nowrap">{statusLabel}</span>
          </span>
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            className="inline-flex h-8 w-8 items-center justify-center rounded-md transition-colors hover:bg-[var(--bg-hover)]"
            style={{ color: "var(--ink-secondary)" }}
          >
            {theme === "dark" ? (
              <Sun className="h-4 w-4" strokeWidth={1.75} />
            ) : (
              <Moon className="h-4 w-4" strokeWidth={1.75} />
            )}
          </button>
        </div>
      </header>

      {drawerOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <button
            type="button"
            aria-label="Close navigation menu"
            className="fixed inset-0 bg-black/50"
            onClick={() => setDrawerOpen(false)}
          />
          <aside
            className="relative z-10 flex h-full w-[260px] flex-col justify-between border-r p-4"
            style={{
              backgroundColor: "var(--bg-sidebar)",
              borderColor: "var(--border)",
            }}
          >
            <div>
              <div className="mb-5 flex items-center justify-between">
                <span className="text-[14px] font-semibold tracking-tight">NEXUS</span>
                <button
                  type="button"
                  onClick={() => setDrawerOpen(false)}
                  aria-label="Close drawer"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-md hover:bg-[var(--bg-hover)]"
                  style={{ color: "var(--ink-secondary)" }}
                >
                  <X className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>
              <nav className="flex flex-col gap-0.5">
                {NAV_ITEMS.map((item) => {
                  const active =
                    item.href === "/" ? normPath === "/" : normPath.startsWith(item.href);
                  return (
                    <Link
                      key={item.href}
                      href={item.href}
                      onClick={() => setDrawerOpen(false)}
                      className="rounded-md px-2.5 py-2 text-[14px] transition-colors hover:bg-[var(--bg-hover)]"
                      style={{
                        color: active ? "var(--ink-primary)" : "var(--ink-secondary)",
                        backgroundColor: active ? "var(--bg-hover)" : "transparent",
                        fontWeight: active ? 500 : 400,
                      }}
                    >
                      {item.label}
                    </Link>
                  );
                })}
                <Link
                  href="/about/"
                  onClick={() => setDrawerOpen(false)}
                  className="rounded-md px-2.5 py-2 text-[14px] transition-colors hover:bg-[var(--bg-hover)]"
                  style={{
                    color: normPath.startsWith("/about/")
                      ? "var(--ink-primary)"
                      : "var(--ink-secondary)",
                    fontWeight: normPath.startsWith("/about/") ? 500 : 400,
                  }}
                >
                  About
                </Link>
              </nav>
            </div>
            <div className="border-t pt-3 text-[12px]" style={{ color: "var(--ink-muted)" }}>
              Gen-0 v0.1 · Client-side WASM
            </div>
          </aside>
        </div>
      )}

      <main className="flex flex-1 flex-col">{children}</main>

      {!isChatRoute && (
        <footer
          className="border-t px-4 py-5 text-[12px]"
          style={{
            borderColor: "var(--border)",
            color: "var(--ink-muted)",
          }}
        >
          <div className="mx-auto flex max-w-[960px] flex-wrap items-center justify-between gap-3">
            <span>NEXUS Gen-0 v0.1 · Experimental 17.46M model · Local WASM inference</span>
            <div className="flex items-center gap-4">
              <Link href="/about/" className="transition-colors hover:text-[var(--ink-primary)]">
                About
              </Link>
              <Link
                href="/docs/#privacy"
                className="transition-colors hover:text-[var(--ink-primary)]"
              >
                Privacy
              </Link>
              <a
                href="https://github.com/sahil-gaund03/nexus-llm"
                target="_blank"
                rel="noopener noreferrer"
                className="transition-colors hover:text-[var(--ink-primary)]"
              >
                GitHub
              </a>
            </div>
          </div>
        </footer>
      )}
    </div>
  );
}
