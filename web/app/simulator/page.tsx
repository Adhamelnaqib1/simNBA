import type { Metadata } from "next";

import { SimulatorLive } from "./SimulatorLive";

export const metadata: Metadata = {
  title: { absolute: "Simulator, simNBA" },
};

export default function SimulatorRoute() {
  return <SimulatorLive />;
}
