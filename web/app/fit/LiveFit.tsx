"use client";

import { liveSource } from "@/lib/results/source";

import { FitPage } from "./FitPage";

/** The site's System fit page. A client wrapper, because the source holds functions a server page cannot pass. */
export function LiveFit() {
  return <FitPage source={liveSource} />;
}
