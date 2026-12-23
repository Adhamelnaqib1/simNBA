import type { Metadata } from "next";

import { TeamSample } from "./TeamSample.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Team builder (sample numbers)",
  robots: { index: false, follow: false },
};

export default function TeamTestPage() {
  return <TeamSample />;
}
