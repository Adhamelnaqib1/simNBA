import type { Metadata } from "next";

import { SimulatorCases } from "./SimulatorCases.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Simulator (sample numbers)",
  robots: { index: false, follow: false },
};

export default function SimulatorTestPage() {
  return <SimulatorCases />;
}
