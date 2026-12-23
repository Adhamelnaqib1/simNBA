"use client";

import { TestedPage } from "@/components/pages/eras/TestedPage";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// The testing page's test route. Every number is a sample from the fixture file meta.json. This file
// is a *.parts.tsx file.

const source = sampleSource();

export function TestedCases() {
  return <TestedPage source={source} />;
}
