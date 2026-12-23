"use client";

import { useSyncExternalStore } from "react";

import { SampleBanner } from "@/components/pages/frame";
import { SimulatorPage } from "@/components/pages/games/SimulatorPage";
import type { PageSource } from "@/lib/results/source";
import type { Outcome, SimAnswer } from "@/lib/results/types";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { longRosterSource } from "./longRoster.parts";
import { sharedRosterSource } from "./sharedRoster.parts";

// The simulator's test page. Every number is a sample. The case is read from ?case= once the page is
// on the client: quick (default), slow (answers wait), failed (the first answer fails, so Retry can
// be tested), firstFails (the first file request fails), problem (the engine names a team's problem).
// This file is a *.parts.tsx file, so it may import the sample wiring.

type Case = "quick" | "loading" | "slow" | "failed" | "firstFails" | "problem" | "roster21" | "roster33" | "tie" | "shared";

const quick = sampleSource();

/** A source whose first simulation fails and whose later ones answer, so Retry really asks again. */
function failingOnce(): PageSource {
  let asked = 0;
  return {
    data: quick.data,
    engine: {
      ...quick.engine,
      simulate: (state, signal): Promise<Outcome<SimAnswer>> => {
        asked += 1;
        if (asked === 1) return Promise.reject(new Error("sample engine failed once"));
        return quick.engine.simulate(state, signal);
      },
    },
  };
}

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

const SOURCES: Record<Case, PageSource> = {
  tie: halfTie(),
  quick,
  loading: sampleSource({ dataDelayMs: 1500 }),
  slow: sampleSource({ delayMs: 600 }),
  failed: failingOnce(),
  firstFails: sampleSource({ dataFails: true }),
  roster21: longRosterSource(4, 21),
  shared: sharedRosterSource(),
  roster33: longRosterSource(4, 33),
  problem: {
    data: quick.data,
    engine: {
      ...quick.engine,
      simulate: async (): Promise<Outcome<SimAnswer>> => ({
        ok: false,
        problem: { kind: "too_few_players", count: 3, side: "home" },
      }),
    },
  },
};

const CASES: readonly string[] = ["loading", "slow", "failed", "firstFails", "problem", "roster21", "roster33", "tie", "shared"];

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
