"use client";

import { liveSource } from "@/lib/results/source";

import { TestedPage } from "@/components/pages/eras/TestedPage";

/** The site's testing page. A client wrapper, because the source holds functions a server page cannot pass. */
export function LiveTested() {
  return <TestedPage source={liveSource} />;
}
