/**
 * The season answer as the page draws it: the standings of each conference and the bars of the
 * win-total chart. Rows are matched to the season's teams by position, never by team id, because
 * the built team's row can share its id with another row of the same season.
 */
import { plain } from "@/components/ui/format";
import type { Conference, SeasonTeam } from "@/lib/data/types";
import type { SeasonAnswer } from "@/lib/results/types";

/** One team's line in a conference table. */
export interface StandingRow {
  /** Unique within the season: the row's position in the answer. */
  readonly key: string;
  readonly name: string;
  readonly built: boolean;
  /** Said beside the built team's name, so the mark is in words as well as colour. Empty for other teams. */
  readonly tag: string;
  /** Mean wins, one decimal. */
  readonly average: string;
  /** The middle 95% of simulated wins, in whole numbers. */
  readonly range: string;
  /** The real record, or "Not over" when the season is not over. */
  readonly record: string;
  readonly wins: number;
}

/** One bar of the win-total chart: the number of simulated seasons with this many wins. */
export interface WinBar {
  readonly wins: number;
  readonly seasons: number;
}

/** A team's name as it was that season. */
function nameOf(team: SeasonTeam): string {
  return `${team.city} ${team.name}`;
}

/**
 * The two conference tables, each sorted by mean wins (the higher first, then by name). The built
 * team takes the place of the team it replaces, so its tag names that team.
 * `builtName` is the built team as it was in its own season.
 */
export function standingsOf(
  answer: SeasonAnswer,
  teams: readonly SeasonTeam[],
  builtName: string,
): Record<Conference, readonly StandingRow[]> {
  if (teams.length !== answer.table.length) {
    throw new RangeError(`The season has ${teams.length} teams, but the answer has ${answer.table.length} rows.`);
  }
  const rows = answer.table.map((row, index): StandingRow & { readonly conf: Conference } => {
    const team = teams[index];
    if (team === undefined) throw new RangeError(`No team at position ${index} of the season.`);
    return {
      key: String(index),
      conf: row.conf,
      name: row.built ? builtName : nameOf(team),
      built: row.built,
      tag: row.built ? `Your team, in place of ${nameOf(team)}` : "",
      average: plain(row.wins.point, 1),
      range: `${plain(row.wins.lo, 0)} to ${plain(row.wins.hi, 0)}`,
      record: row.record === null ? "Not over" : `${row.record.w}-${row.record.l}`,
      wins: row.wins.point,
    };
  });
  const byWins = (a: StandingRow, b: StandingRow): number => b.wins - a.wins || a.name.localeCompare(b.name);
  const of = (conf: Conference): StandingRow[] => rows.filter((row) => row.conf === conf).sort(byWins);
  return { East: of("East"), West: of("West") };
}

/**
 * The x position of the average on the chart: at its own win total, between the centres of the bars
 * it falls among. `first` is the win total of the first bar, `slot` the width of one bar's slot.
 */
export function averageX(average: number, first: number, slot: number): number {
  return (average - first + 0.5) * slot;
}

/**
 * The gap between labelled win totals: 10, or 5 or 1 when 10 would leave fewer than two labels, so a
 * narrow distribution still has its axis read.
 */
export function axisStep(bars: readonly WinBar[]): number {
  for (const step of [10, 5]) {
    if (bars.filter((bar) => bar.wins % step === 0).length >= 2) return step;
  }
  return 1;
}

/** Win totals of room drawn either side of the lowest and highest simulated total. */
const BAR_ROOM = 1;

/**
 * The chart's bars: every win total from the lowest to the highest simulated, with a little room on
 * each side and never outside 0 to the games. A total no simulated season had is a bar of 0.
 */
export function winBars(answer: SeasonAnswer): WinBar[] {
  const totals = answer.winCounts.filter((entry) => entry.seasons > 0).map((entry) => entry.wins);
  if (totals.length === 0) return [];
  const first = Math.max(0, Math.min(...totals) - BAR_ROOM);
  const last = Math.min(answer.games, Math.max(...totals) + BAR_ROOM);
  const bars: WinBar[] = [];
  for (let wins = first; wins <= last; wins += 1) {
    const found = answer.winCounts.find((entry) => entry.wins === wins);
    bars.push({ wins, seasons: found?.seasons ?? 0 });
  }
  return bars;
}
