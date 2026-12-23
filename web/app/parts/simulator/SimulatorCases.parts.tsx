"use client";

import { useSyncExternalStore } from "react";

import { SampleBanner } from "@/components/pages/frame";
import { SimulatorPage } from "@/components/pages/games/SimulatorPage";
import type { PageSource } from "@/lib/results/source";
import type { Outcome, SimAnswer } from "@/lib/results/types";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// The simulator's test page. Every number is a sample. The case is read from ?case= once the page is
// on the client: quick (default), slow (answers wait), failed (the first answer fails, so Retry can
// be tested), firstFails (the first file request fails), problem (the engine names a team's problem).
// This file is a *.parts.tsx file, so it may import the sample wiring.

type Case = "quick" | "slow" | "failed" | "firstFails" | "problem";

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

const SOURCES: Record<Case, PageSource> = {
  quick,
  slow: sampleSource({ delayMs: 600 }),
  failed: failingOnce(),
  firstFails: sampleSource({ dataFails: true }),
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

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return text === "slow" || text === "failed" || text === "firstFails" || text === "problem" ? text : "quick";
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
