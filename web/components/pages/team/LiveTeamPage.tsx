"use client";

import { TeamPage } from "@/components/pages/team/TeamPage";
import { liveSource } from "@/lib/results/source";

/** The team builder on the site: the site's own source, with the real engine. */
export function LiveTeamPage() {
  return <TeamPage source={liveSource} />;
}
