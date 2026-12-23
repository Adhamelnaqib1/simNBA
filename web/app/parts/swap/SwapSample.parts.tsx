"use client";

import { SampleBanner } from "@/components/pages/frame";
import { SwapPage } from "@/components/pages/team/SwapPage";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// Made-up numbers from the fixture files: this page is a test page and is never linked to.
const sample = sampleSource();

export function SwapSample() {
  return (
    <>
      <SampleBanner />
      <SwapPage source={sample} />
    </>
  );
}
