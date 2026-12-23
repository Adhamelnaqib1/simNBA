"use client";

import { TeamPage } from "@/components/pages/team/TeamPage";
import { liveSource } from "@/lib/results/source";

/** The team builder on the site: the site's own source, whose engine is not connected yet. */
export function LiveTeamPage() {
  return <TeamPage source={liveSource} />;
}
