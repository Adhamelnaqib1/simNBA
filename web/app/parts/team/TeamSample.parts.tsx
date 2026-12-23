"use client";

import { useSyncExternalStore } from "react";

import { SampleBanner } from "@/components/pages/frame";
import { TeamPage } from "@/components/pages/team/TeamPage";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// Made-up numbers from the fixture files: this page is a test page and is never linked to.
// The case is read from ?case= once the page is on the client: quick (default), slow (the answer
// waits), failed (the first answer fails, so Retry can be tested up to the result).
const CASES = ["quick", "slow", "failed"] as const;
type Case = (typeof CASES)[number];

/** The first team answer fails and every later one is the sample's, so one Retry shows the result. */
function failFirstAnswer(source: PageSource): PageSource {
  let failed = false;
  return {
    ...source,
    engine: {
      ...source.engine,
      team: async (state, signal) => {
        if (!failed) {
          failed = true;
          throw new Error("sample engine failure");
        }
        return source.engine.team(state, signal);
      },
    },
  };
}

const SOURCES: Record<Case, PageSource> = {
  quick: sampleSource(),
  slow: sampleSource({ delayMs: 600 }),
  failed: failFirstAnswer(sampleSource()),
};

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return CASES.find((name) => name === text) ?? "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

export function TeamSample() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return (
    <>
      <SampleBanner />
      <TeamPage key={which} source={SOURCES[which]} />
    </>
  );
}
