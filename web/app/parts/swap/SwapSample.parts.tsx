"use client";

import { SampleBanner } from "@/components/pages/frame";
import { SwapPage } from "@/components/pages/team/SwapPage";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { longRosterSource } from "../team/longRoster.parts";
import { failFirstSwap, useCase, withSwapProblem } from "../team/sourceCases.parts";

// Made-up numbers from the fixture files: this page is a test page and is never linked to.
// The case is read from ?case= once the page is on the client, as on the team builder test page.
const CASES = ["quick", "slow", "failed", "loading", "firstFails", "problem", "roster20", "roster33"] as const;
type Case = (typeof CASES)[number];

const SOURCES: Record<Case, PageSource> = {
  quick: sampleSource(),
  slow: sampleSource({ delayMs: 600 }),
  failed: failFirstSwap(sampleSource()),
  loading: sampleSource({ dataDelayMs: 1500 }),
  firstFails: sampleSource({ dataFails: true }),
  problem: withSwapProblem(sampleSource()),
  roster20: longRosterSource(20),
  roster33: longRosterSource(33),
};

export function SwapSample() {
  const which = useCase(CASES, "quick");
  return (
    <>
      <SampleBanner />
      <SwapPage key={which} source={SOURCES[which]} />
    </>
  );
}
