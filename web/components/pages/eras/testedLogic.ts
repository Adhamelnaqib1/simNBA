/**
 * Counts for the "How it was tested" page. The counts come from meta.tests; this only adds them up
 * and writes the sentence that says them.
 */
import type { TestResult, Verdict } from "@/lib/data/types";

export type Tallies = Record<Verdict, number>;

/** How many comparisons ended each way. */
export function tallies(tests: readonly TestResult[]): Tallies {
  const counts: Tallies = { beats: 0, ties: 0, loses: 0 };
  for (const test of tests) counts[test.verdict] += 1;
  return counts;
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** "3 wins, 2 ties, 1 loss." with the right plural for each count. */
export function countSentence(counts: Tallies): string {
  return `${plural(counts.beats, "win", "wins")}, ${plural(counts.ties, "tie", "ties")}, ${plural(counts.loses, "loss", "losses")}.`;
}
