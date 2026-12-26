"use client";

import { SeasonPage } from "@/components/pages/season/SeasonPage";
import { liveSource } from "@/lib/results/source";

/** The season simulator on the site, with the site's own source. Client-only, because the source holds functions. */
export function SeasonLive() {
  return <SeasonPage source={liveSource} />;
}
