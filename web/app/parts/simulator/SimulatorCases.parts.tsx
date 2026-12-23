"use client";

import { SampleBanner } from "@/components/pages/frame";
import { SimulatorPage } from "@/components/pages/games/SimulatorPage";
import { sampleSource } from "@/tests/fixtures/sampleSource";

const source = sampleSource();

/** The simulator with sample numbers, for the e2e build only. */
export function SimulatorCases() {
  return (
    <>
      <SampleBanner />
      <SimulatorPage source={source} />
    </>
  );
}
