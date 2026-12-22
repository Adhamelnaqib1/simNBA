import type { Metadata } from "next";

// absolute skips the layout's "%s, simNBA" template, so the home title reads in full.
export const metadata: Metadata = {
  title: { absolute: "Team builder, simNBA" },
};

export default function TeamBuilderPage() {
  return <h1>Team builder</h1>;
}
