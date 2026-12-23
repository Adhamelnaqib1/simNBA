"use client";

import { TradePage } from "@/components/pages/games/TradePage";
import { liveSource } from "@/lib/results/source";

/** The trade lab on the site, with the site's own source. Client-only, because the source holds functions. */
export function TradeLive() {
  return <TradePage source={liveSource} />;
}
