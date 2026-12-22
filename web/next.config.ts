import type { NextConfig } from "next";

// Static export: `next build` writes web/out, which any static host can serve.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
};

export default nextConfig;
