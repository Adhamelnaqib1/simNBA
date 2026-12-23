"use client";

import { SimulatorPage } from "@/components/pages/games/SimulatorPage";
import { liveSource } from "@/lib/results/source";

/** The simulator on the site, with the site's own source. Client-only, because the source holds functions. */
export function SimulatorLive() {
  return <SimulatorPage source={liveSource} />;
}
