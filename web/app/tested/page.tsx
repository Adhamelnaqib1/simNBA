import type { Metadata } from "next";

import { LiveTested } from "./LiveTested";

export const metadata: Metadata = {
  title: "How it was tested",
};

export default function HowItWasTestedPage() {
  return <LiveTested />;
}
