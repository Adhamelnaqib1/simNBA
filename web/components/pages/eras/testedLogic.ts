/**
 * Counts for the "How it was tested" page. The counts come from meta.tests; this only adds them up
 * and writes the sentence that says them.
 */
import { plain } from "@/components/ui/format";
import type { TestResult, ToolPage, Verdict } from "@/lib/data/types";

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

const VERDICT_WORDS: Record<Verdict, string> = {
  beats: "Beats",
  ties: "Ties",
  loses: "Loses",
};

/** The result of one comparison, in a word: the word is the mark, so no colour is needed. */
export function verdictWord(verdict: Verdict): string {
  return VERDICT_WORDS[verdict];
}

/** Whether a range held as often as it should, in words. Fewer is said plainly, never hidden. */
export function coverageWords(coverage: number, nominal: number): string {
  return coverage < nominal ? "Fewer than it should." : "As it should, or more.";
}

/** One group of results: the tool it is for, and its comparisons in the order of the file. */
export interface ToolGroup {
  /** The tool, or null for the results that show on no tool page. */
  readonly tool: ToolPage | null;
  readonly tests: readonly TestResult[];
}

/**
 * Groups the results by the first tool page each one shows, in the order the groups first appear.
 * A result is never moved or put last: the order of the file is kept inside each group.
 */
export function groupByTool(tests: readonly TestResult[]): ToolGroup[] {
  const groups = new Map<ToolPage | null, TestResult[]>();
  for (const test of tests) {
    const tool = test.pages[0] ?? null;
    const group = groups.get(tool) ?? [];
    group.push(test);
    groups.set(tool, group);
  }
  // Results with no tool page go last, so every counted result is shown.
  const ordered = [...groups].filter(([tool]) => tool !== null);
  const rest = groups.get(null);
  if (rest !== undefined) ordered.push([null, rest]);
  return ordered.map(([tool, list]) => ({ tool, tests: list }));
}

/** The pull toward the average, in one sentence: the error with and without it, in the test seasons. */
export function shrinkErrorSentence(error: { readonly before: number; readonly after: number }): string {
  const { before, after } = error;
  const shownBefore = plain(before, 2);
  const shownAfter = plain(after, 2);
  if (after > before) {
    return `In the test seasons it did not help: the error went from ${shownBefore} to ${shownAfter}.`;
  }
  if (after < before) {
    return `In the test seasons the error went from ${shownBefore} to ${shownAfter}.`;
  }
  return `In the test seasons the error stayed at ${shownBefore}.`;
}

/**
 * One sentence on the pull in the simulator's test, worded by its verdict and with both scores.
 * Null when the test is not in the file. The rule was set before the score, which the sentence says.
 */
export function shrinkSimulatorSentence(test: TestResult | null | undefined): string | null {
  if (test === null || test === undefined) return null;
  const scores = `${plain(test.modelScore, 4)} with it, ${plain(test.baselineScore, 4)} without, lower is better.`;
  const lead = {
    beats: "It made the simulator better on the test games:",
    ties: "In the simulator it made no clear difference on the test games:",
    loses: "It made the simulator slightly worse on the test games:",
  }[test.verdict];
  return `${lead} ${scores} The rule was set before we saw that score.`;
}
