import type { Metadata } from "next";
import React from "react";

import { AppShell } from "../components/layout/AppShell.tsx";
import { NexusProvider } from "../components/providers/NexusProvider.tsx";
import "./globals.css";

export const metadata: Metadata = {
  title: "NEXUS Gen-0 — Experimental Small Language Model",
  description:
    "An independently trained 17.46M-parameter language model running client-side via ONNX Runtime Web with transparent research, benchmarks, and architecture docs.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <body>
        <NexusProvider>
          <AppShell>{children}</AppShell>
        </NexusProvider>
      </body>
    </html>
  );
}
