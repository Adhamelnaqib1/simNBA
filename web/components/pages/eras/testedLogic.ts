/**
 * Counts for the "How it was tested" page. The counts come from meta.tests; this only adds them up
 * and writes the sentence that says them.
 */
import { count, percent, plain } from "@/components/ui/format";
import type { TestResult, ToolPage, Verdict } from "@/lib/data/types";
import { STAT_ROWS } from "@/components/pages/eras/eraLogic";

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

/** Decimals that show two significant figures of a score, at least 2 and at most 6. */
function scoreDecimals(x: number): number {
  if (x === 0) return 2;
  const figures = -Math.floor(Math.log10(Math.abs(x))) + 1;
  return Math.min(6, Math.max(2, figures));
}

/**
 * Two scores with enough decimals to tell them apart: two significant figures at least, so a
 * small rate never reads as 0.00, and one more decimal while the two still look equal.
 */
export function scorePair(model: number, baseline: number): [string, string] {
  let digits = Math.max(scoreDecimals(model), scoreDecimals(baseline));
  while (digits < 6 && plain(model, digits) === plain(baseline, digits) && model !== baseline) {
    digits += 1;
  }
  return [plain(model, digits), plain(baseline, digits)];
}

/**
 * The pull toward the average, in one sentence: the typical net rating miss in the test seasons,
 * with and without it. Better, worse and equal are each worded; two different numbers that look
 * equal at two decimals get one decimal more.
 */
export function shrinkErrorSentence(error: { readonly before: number; readonly after: number }): string {
  const { before, after } = error;
  const [shownBefore, shownAfter] = scorePair(before, after);
  const start = `In the test seasons the typical miss for net rating went from ${shownBefore} to ${shownAfter} points per 100 possessions`;
  if (after > before) return `${start}, so it did not help there.`;
  if (after < before) return `${start}, so it helped there.`;
  return `In the test seasons the typical miss for net rating stayed at ${shownBefore} points per 100 possessions, so it made no difference there.`;
}

/** The pull on each rating, in words: the share kept, its likely range and the team seasons behind it. */
export function learnedPullSentence(shrink: {
  readonly factor: number;
  readonly lo: number;
  readonly hi: number;
  readonly n: number;
}): string {
  return `Each rating keeps ${percent(shrink.factor, 0)} of its distance from the average, likely between ${percent(shrink.lo, 0)} and ${percent(shrink.hi, 0)}. This was learned from earlier projections of ${count(shrink.n)} team seasons.`;
}

/** The share of simulator possessions whose five got no usage adjustment, as the contract defines it. */
export function usageMissingSentence(share: number): string {
  return `In the test games, ${percent(share, 0)} of possessions had a five that got no usage adjustment.`;
}

/**
 * Splits the era tests between the grid and a plain table. The grid takes one test per stat and
 * baseline, for the stats it has a row for; everything else goes to the table, so no test is lost.
 */
export function splitEraTests(tests: readonly TestResult[]): {
  readonly cells: TestResult[];
  readonly rest: TestResult[];
} {
  const rows: readonly string[] = STAT_ROWS;
  const seen = new Set<string>();
  const cells: TestResult[] = [];
  const rest: TestResult[] = [];
  for (const test of tests) {
    if (test.stat === null || !rows.includes(test.stat)) {
      rest.push(test);
      continue;
    }
    const cell = `${test.stat}|${test.baseline}`;
    if (seen.has(cell)) {
      rest.push(test);
    } else {
      seen.add(cell);
      cells.push(test);
    }
  }
  return { cells, rest };
}

/** The seasons a test covers, as "1995-96 to 2023-24", or null when the file names no season. */
function seasonSpan(heldout: string): string | null {
  const seasons = heldout.match(/\d{4}-\d{2}/g) ?? [];
  const first = seasons[0];
  const last = seasons[seasons.length - 1];
  if (first === undefined || last === undefined) return null;
  return first === last ? first : `${first} to ${last}`;
}

/** The line above the era grid: its metrics, cases and seasons, in words, from the tests in it. */
export function gridCaption(tests: readonly TestResult[]): string {
  const metrics = unique(tests.map((t) => t.metric)).join("; ");
  const cases = unique(tests.map((t) => count(t.n))).join(" and ");
  const spans = unique(tests.map((t) => seasonSpan(t.heldout)).filter((s): s is string => s !== null));
  const parts = [metrics, `${cases} cases`, ...spans];
  return `${parts.join(", ")}.`;
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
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
