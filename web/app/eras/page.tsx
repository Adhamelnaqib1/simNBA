import type { Metadata } from "next";

import { LiveEras } from "./LiveEras";

export const metadata: Metadata = {
  title: "Era machine",
};

export default function EraMachinePage() {
  return <LiveEras />;
}
