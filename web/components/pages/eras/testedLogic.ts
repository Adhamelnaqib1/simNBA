/**
 * Counts for the "How it was tested" page. The counts come from meta.tests; this only adds them up
 * and writes the sentence that says them.
 */
import { count, percent, plain, sharePercent } from "@/components/ui/format";
import type { SeasonIndex, SimFile, TestResult, ToolPage, Verdict } from "@/lib/data/types";
import { STAT_ROWS } from "@/components/pages/eras/eraLogic";

export type Tallies = Record<Verdict, number>;

/** The usual two-sided 95% line for a clear difference in standard errors, as the System fit page uses it. */
const CLEAR_Z = 1.96;

/**
 * The season simulator's test as one row of the results table, so it reads like the other models'
 * rows: its typical miss in wins against last season's win share.
 */
export function seasonTestRow(test: SeasonIndex["test"]): TestResult {
  return {
    key: "season-simulator",
    pages: [],
    stat: null,
    model: "Season simulator",
    target: "Wins of each team",
    baseline: "Last season's win share",
    metric: "Typical miss in wins (RMSE), lower is better",
    modelScore: test.rmse,
    baselineScore: test.baselineRmse,
    z: test.z,
    verdict: test.verdict,
    n: test.n,
    heldout: test.heldout,
  };
}

/** The gap between the model and its baseline in standard errors, against the line for a clear difference. */
export function seasonZSentence(test: SeasonIndex["test"]): string {
  return `The gap is ${plain(Math.abs(test.z), 1)} standard errors, and a clear difference needs ${plain(CLEAR_Z, 2)}.`;
}

/** How many real win totals fell inside the 95% range, as a count and a share. */
export function seasonRangeSentence(test: SeasonIndex["test"]): string {
  const share = test.n === 0 ? 0 : test.held / test.n;
  return `${count(test.held)} of ${count(test.n)} real win totals (${sharePercent(share)}) were inside the 95% range.`;
}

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

/** The names of the tool pages, as the page shows them. */
const TOOL_NAMES: Record<ToolPage, string> = {
  team: "Team builder",
  swap: "Player swap",
  fit: "System fit",
  eras: "Era machine",
  simulator: "Simulator",
  trade: "Trade lab",
};

/** "A", "A and B" or "A, B and C", for names in order. */
function joinNames(names: readonly string[]): string {
  if (names.length <= 1) return names[0] ?? "";
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/**
 * The heading of a group: every tool page its rows show, in the order they first appear, so a
 * group led by the team builder also names the tools its rows show as well. Results shown on no
 * tool page are titled as such.
 */
export function groupTitle(group: ToolGroup): string {
  if (group.tool === null) return "Shown only here";
  const pages = [...new Set(group.tests.flatMap((t) => t.pages))];
  return joinNames(pages.map((page) => TOOL_NAMES[page]));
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

/** Decimals that show three significant figures of a score, at least 2 and at most 6. */
function scoreDecimals(x: number): number {
  if (x === 0) return 2;
  const figures = -Math.floor(Math.log10(Math.abs(x))) + 2;
  return Math.min(6, Math.max(2, figures));
}

/**
 * Two scores with enough decimals to tell them apart: three significant figures at least, so a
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
 * with and without it. The verdict comes from the file's own row for the pull; with no row, the
 * sentence gives the two numbers and no judgement. Two different numbers that look equal at two
 * decimals get one decimal more.
 */
export function shrinkErrorSentence(
  error: { readonly before: number; readonly after: number },
  verdict: Verdict | null,
): string {
  const [shownBefore, shownAfter] = scorePair(error.before, error.after);
  const start = `In the test seasons the typical miss for net rating went from ${shownBefore} to ${shownAfter} points per 100 possessions`;
  switch (verdict) {
    case "beats":
      return `${start}, so it helped there.`;
    case "loses":
      return `${start}, so it hurt there. ${RULE_SET_FIRST}`;
    case "ties":
      return `${start}. A gap that small can be luck. ${RULE_SET_FIRST}`;
    case null:
      return `${start}.`;
  }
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
  return `In the simulator's test games, ${percent(share, 0)} of possessions had a five that got no usage adjustment.`;
}

/**
 * Splits the era tests between the grid and a plain table. The grid takes one test per stat and
 * baseline, for the stats it has a row for; everything else goes to the table, so no test is lost.
 */
export function splitEraTests(tests: readonly TestResult[]): {
  readonly cells: TestResult[];
  readonly rest: TestResult[];
} {
  // The 3-point percentage has baselines of its own, so it would leave every other row "not tested".
  const rows: readonly string[] = STAT_ROWS.filter((stat) => stat !== "fg3_pct");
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

/**
 * The line above the era grid: for each metric, its cases and seasons, in words. The grid can mix
 * metrics, so each one keeps its own case count rather than sharing one line of counts. Held-out
 * text without a season is the file's own sentence, so it stands as one after the counts.
 */
export function gridCaption(tests: readonly TestResult[]): string {
  return unique(tests.map((t) => t.metric))
    .map((metric) => {
      const own = tests.filter((t) => t.metric === metric);
      const cases = unique(own.map((t) => count(t.n))).join(" and ");
      const heldout = unique(own.map((t) => t.heldout.trim())).filter((text) => text !== "");
      const spans = unique(heldout.map(seasonSpan).filter((span): span is string => span !== null));
      const sentences = heldout.filter((text) => seasonSpan(text) === null);
      return [[metric, `${cases} cases`, ...spans].join(", "), ...sentences]
        .map((sentence) => `${sentence}.`)
        .join(" ");
    })
    .join(" ");
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
}

/** Said once after each tie or loss in the pull sentences: the rule was fixed before the score. */
const RULE_SET_FIRST = "The rule was set before we saw that score.";

/**
 * One sentence on the pull in the simulator's test, worded by its verdict and with both scores.
 * Null when the test is not in the file. The rule was set before the score, which the sentence says.
 */
export function shrinkSimulatorSentence(test: TestResult | null | undefined): string | null {
  if (test === null || test === undefined) return null;
  const [withIt, without] = scorePair(test.modelScore, test.baselineScore);
  const scores = `${withIt} with it, ${without} without, lower is better.`;
  if (test.verdict === "ties") {
    return `In the simulator it made no clear difference on the test games: ${scores} A gap that small can be luck. ${RULE_SET_FIRST}`;
  }
  const lead = test.verdict === "beats" ? "It made the simulator better" : "It made the simulator worse";
  return `${lead} on the test games: ${scores} ${RULE_SET_FIRST}`;
}

/**
 * The held-out check that the simulator draws each five from the minutes. The words follow the
 * file's verdict; the gap and its direction come from the file's difference, never typed in.
 */
export function lineupSentence(check: SimFile["lineupCheck"]): string {
  const gap = Math.abs(check.difference).toFixed(4);
  // A gap that rounds to 0.0000 is not "0.0000 higher": it is the same to the digits shown.
  const side =
    gap === "0.0000"
      ? "the same to four digits"
      : check.difference > 0
        ? `${gap} higher`
        : `${gap} lower`;
  const ok = check.verdict === "sampled_ok";
  const how = ok ? "did as well as" : "did worse than";
  const chance = ok ? "within chance" : "more than chance";
  // A worse verdict is for an unchanged team, which uses its real lineups: its first sentence says so.
  const drawn = ok
    ? "This site draws each five from the minutes, because a team you build has no real lineups."
    : "A team you build has no real lineups, so its fives are drawn from the minutes; an unchanged team uses its real ones.";
  return `${drawn} On ${count(check.n)} test games that ${how} real lineups: its error was ${side}, which is ${chance}.`;
}
