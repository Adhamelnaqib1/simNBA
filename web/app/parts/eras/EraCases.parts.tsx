"use client";

import { useSyncExternalStore } from "react";

import { EraPage } from "@/components/pages/eras/EraPage";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// The Era machine's test page. Every number is a sample. The case is read from ?case= once the page
// is on the client: quick (default), slow (answers wait), broken (every answer fails), firstFails
// (the first file request fails, so Retry can be tested), engineFailsOnce (the first answer fails,
// so Retry can be tested up to the result) and longName (one player has a long name, for a phone).
// This file is a *.parts.tsx file.

const CASES = ["quick", "slow", "broken", "firstFails", "engineFailsOnce", "longName"] as const;
type Case = (typeof CASES)[number];

/** The first answer fails and every later one is the sample's, so one Retry shows the result. */
function failFirstAnswer(source: PageSource): PageSource {
  let failed = false;
  return {
    ...source,
    engine: {
      ...source.engine,
      era: async (state, signal) => {
        if (!failed) {
          failed = true;
          throw new Error("sample engine failure");
        }
        return source.engine.era(state, signal);
      },
    },
  };
}

/** The sample's players with one long name, so the page can be checked at 320px. */
function withLongName(source: PageSource): PageSource {
  const data = source.data;
  return {
    ...source,
    data: {
      ...data,
      loadEraPlayers: async () => {
        const file = await data.loadEraPlayers();
        return {
          players: file.players.map((p) =>
            p.name === "Marlo Quill" ? { ...p, name: "Giannis Antetokounmpo" } : p,
          ),
        };
      },
    },
  };
}

const SOURCES: Record<Case, PageSource> = {
  quick: sampleSource(),
  slow: sampleSource({ delayMs: 600 }),
  broken: sampleSource({ fail: true }),
  firstFails: sampleSource({ dataFails: true }),
  engineFailsOnce: failFirstAnswer(sampleSource()),
  longName: withLongName(sampleSource()),
};

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return CASES.find((name) => name === text) ?? "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

export function EraCases() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return <EraPage key={which} source={SOURCES[which]} />;
}
