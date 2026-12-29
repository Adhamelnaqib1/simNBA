/**
 * Pure helpers for the Era machine and its season strip. No maths here: the numbers come from the
 * engine and the files, and this file only decides how they are laid out and worded.
 */
import { plain } from "@/components/ui/format";
import type { EraIndex, EraPlayer, EraStat, TestResult } from "@/lib/data/types";

/** The stats in the order the table shows them. */
export const STAT_ROWS: readonly (EraStat | "fg3_pct")[] = [
  "pts",
  "fg3a",
  "fg3_pct",
  "fga",
  "fta",
  "oreb",
  "dreb",
  "ast",
  "stl",
  "blk",
  "tov",
  "pf",
];

const STAT_NAMES: Record<EraStat | "fg3_pct", string> = {
  pts: "Points",
  fg3a: "3-point attempts",
  fg3_pct: "3-point percentage",
  fga: "Field goal attempts",
  fta: "Free throw attempts",
  oreb: "Offensive rebounds",
  dreb: "Defensive rebounds",
  ast: "Assists",
  stl: "Steals",
  blk: "Blocks",
  tov: "Turnovers",
  pf: "Fouls",
};

/** The stat's name, written for a reader. */
export function statName(stat: EraStat | "fg3_pct"): string {
  return STAT_NAMES[stat];
}

/** Headroom above the larger end, so a mark never touches the edge of its row. A display margin only. */
const HEADROOM = 1.15;
/** A percentage row always runs from 0% to 60%. */
const PERCENT_TOP = 0.6;

/** The scale of one row: from 0 to a bit above the larger of the recorded and the top of the range. */
export function rangeScale(
  stat: EraStat | "fg3_pct",
  recorded: number | null,
  top: number | null,
): { domain: [number, number] } {
  if (stat === "fg3_pct") return { domain: [0, PERCENT_TOP] };
  const larger = Math.max(recorded ?? 0, top ?? 0);
  return { domain: [0, larger > 0 ? larger * HEADROOM : 1] };
}

/** The season the player was last on the list, and the newest season the index holds. */
export function defaultsFor(
  player: EraPlayer,
  index: EraIndex,
): { from: number; to: number } {
  const from = Math.max(...player.seasons);
  const newest = index.seasons.length - 1;
  return { from, to: newest === from ? 0 : newest };
}

/** The first and the last season the player played, as "1995-96 to 2023-24", or one season alone. */
export function playerSpan(player: EraPlayer, index: EraIndex): string {
  return spanOf(player, index.seasons);
}

function spanOf(player: EraPlayer, seasons: readonly string[]): string {
  const first = seasons[Math.min(...player.seasons)] ?? "";
  const last = seasons[Math.max(...player.seasons)] ?? "";
  return first === last ? first : `${first} to ${last}`;
}

const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"];
const COUNTS = ["", "", "two", "three", "four", "five", "six", "seven", "eight"];

/**
 * The detail line for each player in the Era machine's picker. Two players with one name and one
 * span are told apart by their number of seasons; if those are equal too, by their place in the
 * file ("first of two"), since no other line the picker has differs.
 */
export function pickerDetails(
  players: readonly EraPlayer[],
  seasons: readonly string[],
): ReadonlyMap<number, string> {
  const groups = new Map<string, EraPlayer[]>();
  for (const player of players) {
    const key = `${player.name}\u0000${spanOf(player, seasons)}`;
    groups.set(key, [...(groups.get(key) ?? []), player]);
  }
  const details = new Map<number, string>();
  for (const group of groups.values()) {
    const counts = new Set(group.map((p) => p.seasons.length));
    group.forEach((player, place) => {
      const span = spanOf(player, seasons);
      if (group.length === 1) {
        details.set(player.id, span);
      } else if (counts.size === group.length) {
        details.set(player.id, `${span}, ${player.seasons.length} seasons`);
      } else {
        const count = COUNTS[group.length] ?? String(group.length);
        details.set(player.id, `${span}, ${ORDINALS[place] ?? `No. ${place + 1}`} of ${count}`);
      }
    });
  }
  return details;
}

/** A swap is offered only when the player has a record in the season the move goes to. */
export function swapAllowed(player: EraPlayer, from: number, to: number): boolean {
  return from !== to && player.seasons.includes(to);
}

/** One league era on the strip: its first and last season by position, and its years in words. */
export interface EraBand {
  readonly first: number;
  readonly last: number;
  readonly text: string;
}

/** The league eras of the index, as positions in the season list, with their years. */
export function eraBands(index: EraIndex): EraBand[] {
  return index.eras.flatMap((era) => {
    const first = index.seasons.indexOf(era.first);
    const last = index.seasons.indexOf(era.last);
    if (first < 0 || last < 0) return [];
    const text = first === last ? era.first : `${era.first} to ${era.last}`;
    return [{ first, last, text }];
  });
}

/**
 * The strip's arrow keys: where the target moves to, or null for a key the strip does not use.
 * A key pressed with Cmd, Ctrl or Alt is a shortcut for the browser or the system, so it is ignored.
 */
export function nextTarget(current: number, key: string, count: number, modified = false): number | null {
  if (modified) return null;
  const last = count - 1;
  switch (key) {
    case "ArrowRight":
    case "ArrowDown":
      return Math.min(last, current + 1);
    case "ArrowLeft":
    case "ArrowUp":
      return Math.max(0, current - 1);
    case "Home":
      return 0;
    case "End":
      return last;
    default:
      return null;
  }
}

/** A label to place on the strip. A chosen season has priority 1, an end of the strip 2. */
export interface LabelInput {
  readonly index: number;
  readonly text: string;
  readonly priority: number;
}

/** A label placed: the row it sits on (0 or 1) and its left edge in pixels. */
export interface PlacedLabel {
  readonly index: number;
  readonly text: string;
  readonly row: 0 | 1;
  readonly left: number;
}

/** Two labels stay this far apart, in pixels, on one row. */
const LABEL_GAP = 4;
const LABEL_ROWS: readonly (0 | 1)[] = [0, 1];

/**
 * Places the labels on up to two rows, chosen ones first. A label is centred on its season and
 * kept inside the strip; one that clashes on both rows is dropped, never drawn over another.
 */
export function placeLabels(
  items: readonly LabelInput[],
  position: (index: number) => number,
  width: number,
  labelWidth: (text: string) => number,
): PlacedLabel[] {
  const order = [...items].sort((a, b) => a.priority - b.priority || a.index - b.index);
  const rows: { start: number; end: number }[][] = LABEL_ROWS.map(() => []);
  const placed: PlacedLabel[] = [];
  for (const item of order) {
    const w = labelWidth(item.text);
    const left = Math.max(0, Math.min(position(item.index) - w / 2, width - w));
    const end = left + w;
    const row = LABEL_ROWS.find((r) =>
      (rows[r] ?? []).every((taken) => end + LABEL_GAP <= taken.start || left >= taken.end + LABEL_GAP),
    );
    if (row === undefined) continue;
    rows[row]?.push({ start: left, end });
    placed.push({ index: item.index, text: item.text, row, left });
  }
  return placed.sort((a, b) => a.index - b.index);
}

/**
 * The labels of the two chosen seasons: two when they fit side by side, otherwise one label that
 * spans both, older season first, centred between their marks. `gapPx` is the distance between
 * the two marks.
 */
export function chosenLabels(
  seasons: readonly string[],
  from: number | null,
  to: number | null,
  gapPx: number,
  labelWidth: (text: string) => number,
): LabelInput[] {
  if (from === null || to === null) return [];
  const older = Math.min(from, to);
  const newer = Math.max(from, to);
  const olderText = seasons[older];
  const newerText = seasons[newer];
  if (olderText === undefined || newerText === undefined) return [];
  if (older === newer) return [{ index: older, text: olderText, priority: 1 }];
  const needed = (labelWidth(olderText) + labelWidth(newerText)) / 2 + LABEL_GAP;
  if (gapPx >= needed) {
    return [
      { index: from, text: seasons[from] ?? "", priority: 1 },
      { index: to, text: seasons[to] ?? "", priority: 1 },
    ];
  }
  return [{ index: (older + newer) / 2, text: `${olderText} to ${newerText}`, priority: 1 }];
}

/**
 * The labels of the league eras, placed in one row above the seasons. An era's years are dropped
 * when they are wider than the era's own segment, or when they would touch another label. Only
 * the first row is used, so the band stays one line tall.
 */
export function placeEraLabels(
  bands: readonly EraBand[],
  count: number,
  width: number,
  labelWidth: (text: string) => number,
): PlacedLabel[] {
  const fits = bands.filter(
    (band) => labelWidth(band.text) <= (width * (band.last - band.first + 1)) / count,
  );
  const inputs: LabelInput[] = fits.map((band) => ({
    index: (band.first + band.last) / 2,
    text: band.text,
    priority: 1,
  }));
  return placeLabels(inputs, (index) => ((index + 0.5) / count) * width, width, labelWidth).filter(
    (label) => label.row === 0,
  );
}

/**
 * The caption of the Era table: the player and the two seasons the numbers were asked for, read
 * from the key of the answer on screen, so an old answer kept while a new one loads says its own.
 */
export function eraCaption(key: string, nameOf: (id: number) => string): string {
  const params = new URLSearchParams(key);
  const player = Number(params.get("p"));
  return `${nameOf(player)} in ${params.get("from") ?? ""}, moved to ${params.get("to") ?? ""}`;
}

/**
 * Says why 1979-80 is not in the list, when the list starts at 1980-81: that season has no pace
 * data, so its rates cannot be made. Empty for any other start.
 */
export function seasonHelp(seasons: readonly string[]): string {
  if (seasons[0] !== "1980-81") return "";
  return "1979-80 is not in the list because it has no pace data, so its rates cannot be worked out.";
}

/**
 * Says where the Era machine's seasons stop when the other tools go on to a later season. Both
 * seasons come from the data files, so the sentence follows them. Null when they agree.
 */
export function seasonsEndSentence(index: EraIndex, latestSeason: string): string | null {
  const last = index.seasons[index.seasons.length - 1];
  if (last === undefined || last === latestSeason) return null;
  return `The Era machine's seasons end at ${last}. The other tools use seasons to ${latestSeason}.`;
}

/** The marks for one stat: each losing comparison in words, from the tests of the Era machine. */
export function marksFor(tests: readonly TestResult[], stat: EraStat | "fg3_pct"): string[] {
  return tests
    .filter((t) => t.pages.includes("eras") && t.stat === stat && t.verdict === "loses")
    .map((t) => `Less accurate than ${t.baseline.toLowerCase()} in our tests`);
}

/** The 3-point rate is the model's estimate, evened out for few shots, never the recorded rate. */
export const ESTIMATE_MARK = "Both are estimates, evened out for few shots";
export const TOP_END_MARK = "The top end is above every regular player's rate per minute that season";

/** The first note of the result: the numbers are per game, at the minutes the player played. */
export function minutesNote(minutesPerGame: number): string {
  return `Per game, at ${plain(minutesPerGame, 1)} minutes a game in both seasons: the real minutes of the season played.`;
}

/** The range is for a change of league and of years, not of minutes: the page says so. */
export const RANGE_MINUTES_NOTE = "It does not cover a change in minutes.";

/** The marks under a row's stat name, in the order the page shows them. */
export function rowMarks(
  stat: EraStat | "fg3_pct",
  tests: readonly TestResult[],
  aboveReal: boolean,
): string[] {
  return [
    ...(stat === "fg3_pct" ? [ESTIMATE_MARK] : []),
    ...marksFor(tests, stat),
    ...(aboveReal ? [TOP_END_MARK] : []),
  ];
}

/** The heading: the player in the season moved to, once both are chosen. */
export function headTitle(
  name: string | null,
  from: string | null,
  to: string | null,
  problem: boolean,
): string {
  // A question that ends in a problem names no season: the problem sentence says what is wrong.
  if (problem || name === null || from === null || to === null) return "Move a player to another season";
  return `${name} in ${to}`;
}

/** The line under the heading: which season moved to which league, or the plain rule before that. */
export function headNote(from: string | null, to: string | null): string {
  if (from === null || to === null) return "Per game. The same season, moved to another year's league.";
  return `The ${from} season, moved to the ${to} league. Per game.`;
}
