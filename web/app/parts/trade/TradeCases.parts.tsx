"use client";

import { useSyncExternalStore } from "react";

import { SampleBanner } from "@/components/pages/frame";
import { TradePage } from "@/components/pages/games/TradePage";
import type { PageSource } from "@/lib/results/source";
import type { Outcome, TradeAnswer } from "@/lib/results/types";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { longRosterSource } from "../simulator/longRoster.parts";
import { sharedTradeSource } from "./sharedTrade.parts";

// The trade lab's test page. Every number is a sample. The case is read from ?case= once the page is
// on the client: quick (default), loading (the files wait), slow (answers wait), failed (the first
// answer fails, so Retry can be tested), firstFails (the first file request fails), problem (the
// engine names the first team's problem), roster21 and roster33 (a long roster), shared (two players
// on both teams). This file is a *.parts.tsx file, so it may import the sample wiring.

type Case = "quick" | "loading" | "slow" | "failed" | "firstFails" | "problem" | "roster21" | "roster33" | "shared";

const quick = sampleSource();

/** A source whose first trade fails and whose later ones answer, so Retry really asks again. */
function failingOnce(): PageSource {
  let asked = 0;
  return {
    data: quick.data,
    engine: {
      ...quick.engine,
      trade: (state, signal): Promise<Outcome<TradeAnswer>> => {
        asked += 1;
        if (asked === 1) return Promise.reject(new Error("sample engine failed once"));
        return quick.engine.trade(state, signal);
      },
    },
  };
}

const SOURCES: Record<Case, PageSource> = {
  quick,
  loading: sampleSource({ dataDelayMs: 1500 }),
  slow: sampleSource({ delayMs: 600 }),
  failed: failingOnce(),
  firstFails: sampleSource({ dataFails: true }),
  roster21: longRosterSource(4, 21),
  shared: sharedTradeSource(),
  roster33: longRosterSource(4, 33),
  problem: {
    data: quick.data,
    engine: {
      ...quick.engine,
      trade: async (): Promise<Outcome<TradeAnswer>> => ({
        ok: false,
        problem: { kind: "too_few_players", count: 3, side: "a" },
      }),
    },
  },
};

const CASES: readonly string[] = ["loading", "slow", "failed", "firstFails", "problem", "roster21", "roster33", "shared"];

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return CASES.includes(text as Case) ? (text as Case) : "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

/** The trade lab with sample numbers, for the e2e build only. */
export function TradeCases() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return (
    <>
      <SampleBanner />
      <TradePage key={which} source={SOURCES[which]} />
    </>
  );
}
