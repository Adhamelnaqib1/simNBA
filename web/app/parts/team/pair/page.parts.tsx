import type { Metadata } from "next";

import { TeamPair } from "./TeamPair.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Two team editors (sample numbers)",
  robots: { index: false, follow: false },
};

export default function TeamPairTestPage() {
  return <TeamPair />;
}
