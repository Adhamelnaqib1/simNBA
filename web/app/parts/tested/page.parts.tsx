import type { Metadata } from "next";

import { SampleBanner } from "@/components/pages/frame";

import { TestedCases } from "./TestedCases.parts";

// Test pages show made-up numbers. They are kept out of search and out of the normal build.
export const metadata: Metadata = {
  title: "How it was tested (sample numbers)",
  robots: "noindex",
};

export default function TestedTestPage() {
  return (
    <>
      <SampleBanner />
      <TestedCases />
    </>
  );
}
