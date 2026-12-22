import type { NextConfig } from "next";

// The test pages with sample numbers (app/parts/page.parts.tsx) are routes only in the e2e build,
// which sets SIMNBA_PARTS=1 (npm run build:e2e). A normal build reads `page.parts.tsx` as a plain
// file, so no test page reaches the real site.
const pageExtensions =
  process.env.SIMNBA_PARTS === "1" ? ["tsx", "ts", "parts.tsx"] : ["tsx", "ts"];

// Static export: `next build` writes web/out, which any static host can serve.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  pageExtensions,
};

export default nextConfig;
