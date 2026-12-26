"use client";

import { useSyncExternalStore } from "react";

import { SampleBanner } from "@/components/pages/frame";
import { SeasonPage } from "@/components/pages/season/SeasonPage";
import type { SeasonFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { Outcome, SeasonAnswer } from "@/lib/results/types";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { thirtyTeamAnswer, thirtyTeamFile } from "./thirtyTeams.parts";

// The season simulator's test page. Every number is a sample. The case is read from ?case= once the
// page is on the client: quick (default), loading (the files wait), slow (answers wait), failed (the
// first Play fails, so Retry can be tested), problem (the engine names a problem), firstFails (the
// first file request fails), yearFails (the first file of 2012-13 fails, so the year's Retry can be
// tested), yearLate (the file of 2012-13 waits, so a late answer can be checked) and missingTeam (2012-13
// has no team 2, so a link that replaces team 2 in that season can be checked) and thirty (2025-26 has
// thirty teams, fifteen a conference, 82 games and long names, for the standings and the chart). A link to the page
// with ?t=, ?y=, ?in=, ?r= and ?seed= is read as it is; the test pages' fixture data holds two seasons.
// This file is a *.parts.tsx file, so it may import the sample wiring.

const CASES = [
  "quick",
  "loading",
  "slow",
  "failed",
  "problem",
  "firstFails",
  "yearFails",
  "yearLate",
  "missingTeam",
  "thirty",
] as const;
type Case = (typeof CASES)[number];

const quick = sampleSource();

/** A source whose first season answer is replaced by `ending`; every other answer is the sample's. */
function firstPlay(ending: () => Promise<Outcome<SeasonAnswer>>): PageSource {
  let asked = false;
  return {
    data: quick.data,
    engine: {
      ...quick.engine,
      season: (state, signal): Promise<Outcome<SeasonAnswer>> => {
        if (asked) return quick.engine.season(state, signal);
        asked = true;
        return ending();
      },
    },
  };
}

/** The first request for one season's file fails once, as a dead network would; its Retry then works. */
function failSeasonOnce(source: PageSource, season: string): PageSource {
  let asked = false;
  const loadSeason = async (name: string): Promise<SeasonFile> => {
    if (name === season && !asked) {
      asked = true;
      throw new TypeError("Failed to fetch");
    }
    return source.data.loadSeason(name);
  };
  return { ...source, data: { ...source.data, loadSeason } };
}

/** One season's file without the team with this id, as a season the team did not play would be. */
function withoutTeamIn(source: PageSource, season: string, teamId: number): PageSource {
  const loadSeason = async (name: string): Promise<SeasonFile> => {
    const file = await source.data.loadSeason(name);
    return name === season ? { ...file, teams: file.teams.filter((t) => t.id !== teamId) } : file;
  };
  return { ...source, data: { ...source.data, loadSeason } };
}

/** One season's file answers only after `ms`, so a change of year can be overtaken by another. */
function delaySeason(source: PageSource, season: string, ms: number): PageSource {
  const loadSeason = async (name: string): Promise<SeasonFile> => {
    if (name === season) await new Promise((resolve) => setTimeout(resolve, ms));
    return source.data.loadSeason(name);
  };
  return { ...source, data: { ...source.data, loadSeason } };
}

const problem = async (): Promise<Outcome<SeasonAnswer>> => ({
  ok: false,
  problem: { kind: "too_few_players", count: 3 },
});

/** The season 2025-26 has thirty teams; every other file and answer is the sample's. */
function thirtyTeams(source: PageSource): PageSource {
  const loadSeason = async (name: string): Promise<SeasonFile> =>
    name === "2025-26" ? thirtyTeamFile() : source.data.loadSeason(name);
  return {
    data: { ...source.data, loadSeason },
    engine: {
      ...source.engine,
      season: async (state) => thirtyTeamAnswer(state),
    },
  };
}

const SOURCES: Record<Case, PageSource> = {
  quick,
  loading: sampleSource({ dataDelayMs: 1500 }),
  slow: sampleSource({ delayMs: 600 }),
  failed: firstPlay(() => Promise.reject(new Error("sample engine failed once"))),
  problem: { data: quick.data, engine: { ...quick.engine, season: problem } },
  firstFails: sampleSource({ dataFails: true }),
  yearFails: failSeasonOnce(quick, "2012-13"),
  yearLate: delaySeason(quick, "2012-13", 1200),
  missingTeam: withoutTeamIn(quick, "2012-13", 2),
  thirty: thirtyTeams(quick),
};

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return CASES.find((name) => name === text) ?? "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

/** The season simulator with sample numbers, for the e2e build only. */
export function SeasonCases() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return (
    <>
      <SampleBanner />
      <SeasonPage key={which} source={SOURCES[which]} />
    </>
  );
}
