/**
 * The words for the margin histogram. Pure, so the sentence and the axis words are unit tested
 * on their own. Margins are home points minus away points; the words name the side that is ahead.
 */
import { count, plain } from "@/components/ui/format";
import type { Estimate } from "@/lib/results/types";

/** A margin in words: the side that is ahead and its points, whole points or a level game. */
export function teamBy(value: number, homeName: string, awayName: string): string {
  const points = Math.round(Math.abs(value));
  if (points === 0) return "level";
  return `${value > 0 ? homeName : awayName} by ${count(points)}`;
}

/** An axis tick in points with no sign. The team names sit at the two ends of the axis. */
export function tickWord(tick: number): string {
  return count(Math.round(Math.abs(tick)));
}

/** The one sentence under the histogram: the games, the average and the middle 95% of games. */
export function marginSummary(input: {
  readonly games: number;
  readonly homeName: string;
  readonly awayName: string;
  readonly margin: Estimate;
}): string {
  const { games, homeName, awayName, margin } = input;
  const average =
    Math.abs(margin.point) < 0.05
      ? "level"
      : `${margin.point > 0 ? homeName : awayName} by ${plain(Math.abs(margin.point), 1)}`;
  const low = teamBy(margin.lo, homeName, awayName);
  const high = teamBy(margin.hi, homeName, awayName);
  return (
    `${count(games)} games. Average margin: ${average}. ` +
    `Most games land between ${low} and ${high}.`
  );
}
