import type { Metadata } from "next";

import { SampleBanner } from "@/components/pages/frame";

import { EraCases } from "./EraCases.parts";

// Test pages show made-up numbers. They are kept out of search and out of the normal build.
export const metadata: Metadata = {
  title: "Era machine (sample numbers)",
  robots: "noindex",
};

export default function EraTestPage() {
  return (
    <>
      <SampleBanner />
      <EraCases />
    </>
  );
}
