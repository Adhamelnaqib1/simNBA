"use client";

import { SampleBanner } from "@/components/pages/frame";
import { TeamPage } from "@/components/pages/team/TeamPage";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// Made-up numbers from the fixture files: this page is a test page and is never linked to.
const sample = sampleSource();

export function TeamSample() {
  return (
    <>
      <SampleBanner />
      <TeamPage source={sample} />
    </>
  );
}
