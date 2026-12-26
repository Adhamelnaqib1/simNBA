import type { Metadata } from "next";

import { SwapSample } from "./SwapSample.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Player swap (sample numbers)",
  robots: { index: false, follow: false },
};

export default function SwapTestPage() {
  return <SwapSample />;
}
