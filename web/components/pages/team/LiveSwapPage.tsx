"use client";

import { SwapPage } from "@/components/pages/team/SwapPage";
import { liveSource } from "@/lib/results/source";

/** The player swap on the site: the site's own source, whose engine is not connected yet. */
export function LiveSwapPage() {
  return <SwapPage source={liveSource} />;
}
