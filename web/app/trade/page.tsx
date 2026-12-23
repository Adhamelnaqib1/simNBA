import type { Metadata } from "next";

import { TradeLive } from "./TradeLive";

export const metadata: Metadata = {
  title: { absolute: "Trade lab, simNBA" },
};

export default function TradeRoute() {
  return <TradeLive />;
}
