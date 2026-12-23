import type { Metadata } from "next";

import { FrameCases } from "./FrameCases.parts";

// A test page: noindex, so search engines never list the sample numbers it shows.
export const metadata: Metadata = {
  title: "Shared frame test page",
  robots: { index: false, follow: false },
};

export default function FrameTestPage() {
  return <FrameCases />;
}
