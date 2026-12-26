"use client";

import { SampleBanner } from "@/components/pages/frame";
import { TeamPage } from "@/components/pages/team/TeamPage";
import type { PageSource } from "@/lib/results/source";
import { sampleTeams } from "./wholeTenths.parts";

import { longRosterSource } from "./longRoster.parts";
import { delaySeason, failFirstTeam, failSeasonOnce, useCase, withTeamProblem, withoutTeamIn } from "./sourceCases.parts";

// Made-up numbers from the fixture files: this page is a test page and is never linked to.
// The case is read from ?case= once the page is on the client: quick (default), slow (the answer
// waits), failed (the first answer fails, so Retry can be tested up to the result), loading (the data
// files wait), firstFails (the first file request fails, so Retry can be tested), problem (the engine
// names a problem), roster20 and roster33 (every team has that many players), seasonFails (the first
// file of 2012-13 fails, so the picker's Retry can be tested) and seasonLate (2012-13's file waits, so a
// late answer can be checked) and missingTeam (2012-13 has no team 2, so a link to it can be checked).
const CASES = [
  "quick",
  "slow",
  "failed",
  "loading",
  "firstFails",
  "problem",
  "roster20",
  "roster33",
  "seasonFails",
  "seasonLate",
  "missingTeam",
] as const;
type Case = (typeof CASES)[number];

const SOURCES: Record<Case, PageSource> = {
  quick: sampleTeams(),
  slow: sampleTeams({ delayMs: 600 }),
  failed: failFirstTeam(sampleTeams()),
  loading: sampleTeams({ dataDelayMs: 1500 }),
  firstFails: sampleTeams({ dataFails: true }),
  problem: withTeamProblem(sampleTeams()),
  roster20: longRosterSource(20),
  roster33: longRosterSource(33),
  missingTeam: withoutTeamIn(sampleTeams(), "2012-13", 2),
  seasonFails: failSeasonOnce(sampleTeams(), "2012-13"),
  seasonLate: delaySeason(sampleTeams(), "2012-13", 1200),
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
