import type { Problem } from "@/lib/results/types";
import { plain } from "@/components/ui/format";

/** Minutes as a reader writes them: a whole number as it is, a half as 52.5. */
function minutesText(minutes: number): string {
  return Number.isInteger(minutes) ? String(minutes) : plain(minutes, 1);
}

/** One plain sentence for each kind of problem, saying what to change. */
export function problemSentence(problem: Problem, nameOf: (playerId: number) => string): string {
  switch (problem.kind) {
    case "not_connected":
      return "The numbers are not connected yet.";
    case "minutes_total":
      return `The minutes add up to ${minutesText(problem.total)} and must add up to 240: change them until they do.`;
    case "minutes_player":
      return `No player can play more than 48 minutes, so lower ${nameOf(problem.playerId)} from ${minutesText(problem.minutes)} to 48 or less.`;
    case "too_few_players":
      return `A team needs five players, and this one has ${problem.count}, so add players until it has five.`;
    case "not_recorded":
      return `The ${problem.season} season has no record for this, so pick another season.`;
  }
}
