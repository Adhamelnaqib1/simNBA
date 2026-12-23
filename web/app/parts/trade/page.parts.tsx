import type { Metadata } from "next";

import { TradeCases } from "./TradeCases.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Trade lab (sample numbers)",
  robots: { index: false, follow: false },
};

export default function TradeTestPage() {
  return <TradeCases />;
}
