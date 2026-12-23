import type { Metadata } from "next";

import { LiveFit } from "./LiveFit";

export const metadata: Metadata = {
  title: "System fit",
};

export default function SystemFitPage() {
  return <LiveFit />;
}
