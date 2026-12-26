import type { Metadata } from "next";

import { SeasonCases } from "./SeasonCases.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Season simulator (sample numbers)",
  robots: { index: false, follow: false },
};

export default function SeasonTestPage() {
  return <SeasonCases />;
}
