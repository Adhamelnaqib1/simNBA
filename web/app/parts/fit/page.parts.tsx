import type { Metadata } from "next";

import { SampleBanner } from "@/components/pages/frame";

import { FitCases } from "./FitCases.parts";

// Test pages show made-up numbers. They are kept out of search and out of the normal build.
export const metadata: Metadata = {
  title: "System fit (sample numbers)",
  robots: "noindex",
};

export default function FitTestPage() {
  return (
    <>
      <SampleBanner />
      <FitCases />
    </>
  );
}
