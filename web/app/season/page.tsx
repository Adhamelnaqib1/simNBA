import type { Metadata } from "next";

import { SeasonLive } from "./SeasonLive";

export const metadata: Metadata = {
  title: { absolute: "Season simulator, simNBA" },
};

export default function SeasonRoute() {
  return <SeasonLive />;
}
