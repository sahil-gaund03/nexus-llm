import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: {
    unoptimized: true,
  },
  eslint: {
    ignoreDuringBuilds: true,
  },
  // Allow Next.js to type-check & bundle existing Phase 2C TypeScript modules cleanly.
  typescript: {
    ignoreBuildErrors: false,
  },
};

export default nextConfig;
