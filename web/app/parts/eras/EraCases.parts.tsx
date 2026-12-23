"use client";

import { useSyncExternalStore } from "react";

import { EraPage } from "@/components/pages/eras/EraPage";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// The Era machine's test page. Every number is a sample. The case is read from ?case= once the page
// is on the client: quick (default), slow (answers wait), broken (every answer fails), firstFails
// (the first file request fails, so Retry can be tested). This file is a *.parts.tsx file.

type Case = "quick" | "slow" | "broken" | "firstFails";

const SOURCES: Record<Case, PageSource> = {
  quick: sampleSource(),
  slow: sampleSource({ delayMs: 600 }),
  broken: sampleSource({ fail: true }),
  firstFails: sampleSource({ dataFails: true }),
};

function caseFromAddress(): Case {
  const text = new URLSearchParams(window.location.search).get("case");
  return text === "slow" || text === "broken" || text === "firstFails" ? text : "quick";
}

// The server and the first client render use the default case; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

export function EraCases() {
  const which = useSyncExternalStore(NO_LISTENERS, caseFromAddress, () => "quick" as Case);
  return <EraPage key={which} source={SOURCES[which]} />;
}
