"use client";

import { EraPage } from "@/components/pages/eras/EraPage";
import { liveSource } from "@/lib/results/source";

/** The site's Era machine. A client wrapper, because the source holds functions a server page cannot pass. */
export function LiveEras() {
  return <EraPage source={liveSource} />;
}
