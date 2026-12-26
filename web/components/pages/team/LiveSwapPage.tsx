"use client";

import { SwapPage } from "@/components/pages/team/SwapPage";
import { liveSource } from "@/lib/results/source";

/** The player swap on the site: the site's own source, with the real engine. */
export function LiveSwapPage() {
  return <SwapPage source={liveSource} />;
}
