"use client";

import { SampleBanner } from "@/components/pages/frame";
import { TeamPage } from "@/components/pages/team/TeamPage";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { longRosterSource } from "./longRoster.parts";
import { failFirstTeam, useCase, withTeamProblem } from "./sourceCases.parts";

// Made-up numbers from the fixture files: this page is a test page and is never linked to.
// The case is read from ?case= once the page is on the client: quick (default), slow (the answer
// waits), failed (the first answer fails, so Retry can be tested up to the result), loading (the data
// files wait), firstFails (the first file request fails, so Retry can be tested), problem (the engine
// names a problem), roster20 and roster33 (every team has that many players).
const CASES = ["quick", "slow", "failed", "loading", "firstFails", "problem", "roster20", "roster33"] as const;
type Case = (typeof CASES)[number];

const SOURCES: Record<Case, PageSource> = {
  quick: sampleSource(),
  slow: sampleSource({ delayMs: 600 }),
  failed: failFirstTeam(sampleSource()),
  loading: sampleSource({ dataDelayMs: 1500 }),
  firstFails: sampleSource({ dataFails: true }),
  problem: withTeamProblem(sampleSource()),
  roster20: longRosterSource(20),
  roster33: longRosterSource(33),
};

export function TeamSample() {
  const which = useCase(CASES, "quick");
  return (
    <>
      <SampleBanner />
      <TeamPage key={which} source={SOURCES[which]} />
    </>
  );
}
