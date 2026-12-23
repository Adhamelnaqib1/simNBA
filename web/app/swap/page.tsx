import type { Metadata } from "next";

import { LiveSwapPage } from "@/components/pages/team/LiveSwapPage";

export const metadata: Metadata = {
  title: "Player swap",
};

export default function PlayerSwapPage() {
  return <LiveSwapPage />;
}
