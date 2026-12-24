"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function isSafeHttpUrl(raw?: string): string | null {
  if (!raw) return null;
  try {
    const u = new URL(raw);
    if (u.protocol === "https:" || u.protocol === "http:") {
      return u.toString();
    }
    return null;
  } catch {
    return null;
  }
}

export function SafeMarkdown({ content }: { content: string }) {
  return (
    <div className="nexus-prose break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          // Explicitly disable remote Markdown images so model output never triggers external requests.
          img: ({ alt }) => (
            <span
              className="inline-block rounded px-1.5 py-0.5 font-mono text-[12px]"
              style={{
                backgroundColor: "var(--bg-surface)",
                color: "var(--ink-muted)",
              }}
            >
              [Image disabled: {alt?.trim() || "remote image"}]
            </span>
          ),
          a: ({ href, children }) => {
            const safe = isSafeHttpUrl(href);
            if (!safe) {
              return <span>{children}</span>;
            }
            return (
              <a href={safe} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
