"use client";

import { SampleBanner } from "@/components/pages/frame";
import { TradePage } from "@/components/pages/games/TradePage";
import { sampleSource } from "@/tests/fixtures/sampleSource";

const source = sampleSource();

/** The trade lab with sample numbers, for the e2e build only. */
export function TradeCases() {
  return (
    <>
      <SampleBanner />
      <TradePage source={source} />
    </>
  );
}
