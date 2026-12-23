"use client";

import { useSyncExternalStore } from "react";

import { FitPage } from "@/components/pages/eras/FitPage";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// The System fit test page. Every number is a sample. The case is read from ?case= once the page is
// on the client: quick (default), slow, broken, firstFails, engineFailsOnce (the first answer fails,
// so Retry can be tested up to the result). This file is a *.parts.tsx file.

const CASES = ["quick", "slow", "broken", "firstFails", "engineFailsOnce"] as const;
type Case = (typeof CASES)[number];

/** The first answer fails and every later one is the sample's, so one Retry shows the result. */
function failFirstAnswer(source: PageSource): PageSource {
  let failed = false;
  return {
    ...source,
    engine: {
      ...source.engine,
      fit: async (state, signal) => {
        if (!failed) {
          failed = true;
          throw new Error("sample engine failure");
        }
        return source.engine.fit(state, signal);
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
};

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return CASES.find((name) => name === text) ?? "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

export function FitCases() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return <FitPage key={which} source={SOURCES[which]} />;
}
