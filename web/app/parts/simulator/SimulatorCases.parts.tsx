"use client";

import { useSyncExternalStore } from "react";

import { SampleBanner } from "@/components/pages/frame";
import { SimulatorPage } from "@/components/pages/games/SimulatorPage";
import type { PageSource } from "@/lib/results/source";
import type { Outcome, SimAnswer } from "@/lib/results/types";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { longRosterSource } from "./longRoster.parts";

// The simulator's test page. Every number is a sample. The case is read from ?case= once the page is
// on the client: quick (default), loading (the files wait), slow (answers wait), failed (the first
// answer fails, so Retry can be tested), secondFails and secondProblem (the second answer fails, or
// names a problem), firstFails (the first file request fails), problem (the engine names a team's
// problem), roster21 and roster33 (a long roster), tie (50.5% home wins), noHalvard2012 (Halvard has no 2012-13 season file).
// This file is a *.parts.tsx file, so it may import the sample wiring.

type Case =
  | "quick"
  | "loading"
  | "slow"
  | "failed"
  | "secondFails"
  | "secondProblem"
  | "firstFails"
  | "problem"
  | "roster21"
  | "roster33"
  | "tie"
  | "noHalvard2012";

const quick = sampleSource();

/** A source whose simulation number `nth` ends with `ending`; every other one answers. */
function endingAt(nth: number, ending: () => Promise<Outcome<SimAnswer>>): PageSource {
  let asked = 0;
  return {
    data: quick.data,
    engine: {
      ...quick.engine,
      simulate: (state, signal): Promise<Outcome<SimAnswer>> => {
        asked += 1;
        return asked === nth ? ending() : quick.engine.simulate(state, signal);
      },
    },
  };
}

const failure = (): Promise<Outcome<SimAnswer>> => Promise.reject(new Error("sample engine failed once"));
const problem = async (): Promise<Outcome<SimAnswer>> => ({
  ok: false,
  problem: { kind: "too_few_players", count: 3, side: "home" },
});

/** The same engine, but the home side wins 50.5% of games: the shares then depend on the rounding rule. */
function halfTie(): PageSource {
  return {
    data: quick.data,
    engine: {
      ...quick.engine,
      simulate: async (state, signal): Promise<Outcome<SimAnswer>> => {
        const answer = await quick.engine.simulate(state, signal);
        if (!answer.ok) return answer;
        return { ok: true, value: { ...answer.value, homeWins: { point: 0.505, lo: 0.47, hi: 0.54 } } };
      },
    },
  };
}

/** The fixture with Halvard left out of its 2012-13 season file, so a link to that team and year finds no team. */
function missingIn2012(): PageSource {
  const base = sampleSource();
  return {
    engine: base.engine,
    data: {
      ...base.data,
      loadSeason: async (season) => {
        const file = await base.data.loadSeason(season);
        return season === "2012-13" ? { ...file, teams: file.teams.filter((t) => t.id !== HALVARD) } : file;
      },
    },
  };
}

const HALVARD = 4;

const SOURCES: Record<Case, PageSource> = {
  tie: halfTie(),
  quick,
  loading: sampleSource({ dataDelayMs: 1500 }),
  slow: sampleSource({ delayMs: 600 }),
  failed: endingAt(1, failure),
  secondFails: endingAt(2, failure),
  secondProblem: endingAt(2, problem),
  firstFails: sampleSource({ dataFails: true }),
  roster21: longRosterSource(4, 21),
  roster33: longRosterSource(4, 33),
  noHalvard2012: missingIn2012(),
  problem: { data: quick.data, engine: { ...quick.engine, simulate: problem } },
};

const CASES: readonly string[] = Object.keys(SOURCES);

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return CASES.includes(text as Case) ? (text as Case) : "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

/** The simulator with sample numbers, for the e2e build only. */
export function SimulatorCases() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return (
    <>
      <SampleBanner />
      <SimulatorPage key={which} source={SOURCES[which]} />
    </>
  );
}
