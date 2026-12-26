import type { Metadata } from "next";

import { LiveTeamPage } from "@/components/pages/team/LiveTeamPage";

// absolute skips the layout's "%s, simNBA" template, so the home title reads in full.
export const metadata: Metadata = {
  title: { absolute: "Team builder, simNBA" },
};

export default function TeamBuilderPage() {
  return <LiveTeamPage />;
}
