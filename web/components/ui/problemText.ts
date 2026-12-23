import type { Problem, Side } from "@/lib/results/types";
import { plain } from "@/components/ui/format";

/** Minutes as a reader writes them: a whole number as it is, a half as 52.5. */
function minutesText(minutes: number): string {
  return Number.isInteger(minutes) ? String(minutes) : plain(minutes, 1);
}

/**
 * One plain sentence for each kind of problem, saying what to change. The team is named only when
 * the problem says which side it is about and the page gives that side's name.
 */
export function problemSentence(
  problem: Problem,
  nameOf: (playerId: number) => string,
  sideName?: (side: Side) => string,
): string {
  switch (problem.kind) {
    case "not_connected":
      return "The numbers are not connected yet.";
    case "incomplete":
      return "Something is still missing: finish your choices to see the numbers.";
    case "minutes_total":
      // A total that is not a finite number has no value to show, so the sentence says that.
      if (!Number.isFinite(problem.total)) {
        return "The minutes do not add up to a number, so set them again.";
      }
      if (problem.side !== undefined && sideName !== undefined) {
        return `The minutes for ${sideName(problem.side)} add up to ${minutesText(problem.total)} and must add up to 240: change them until they do.`;
      }
      return `The minutes add up to ${minutesText(problem.total)} and must add up to 240: change them until they do.`;
    case "minutes_player":
      // The player's name is enough here, so the side is left out.
      if (!Number.isFinite(problem.minutes) || problem.minutes < 0) {
        return `The minutes for ${nameOf(problem.playerId)} are not a number from 0 to 48, so set them again.`;
      }
      return `No player can play more than 48 minutes, so lower ${nameOf(problem.playerId)} from ${minutesText(problem.minutes)} to 48 or less.`;
    case "too_few_players":
      // Counted are the players with minutes: a player with none cannot fill a place in the five.
      if (problem.side !== undefined && sideName !== undefined) {
        return `A team needs five players with minutes. ${sideName(problem.side)} has ${problem.count}, so give another player minutes or add one.`;
      }
      return `A team needs five players with minutes. This one has ${problem.count}, so give another player minutes or add one.`;
    case "duplicate_player": {
      const name = nameOf(problem.playerId);
      return `${name} is on both sides, so take ${name} off one of them.`;
    }
    case "unknown_player":
      return `${nameOf(problem.playerId)} is not in this data, so pick someone else.`;
    case "no_player_data":
      return `There is not enough data on ${nameOf(problem.playerId)} for this, so pick someone else.`;
    case "did_not_play":
      return `${nameOf(problem.playerId)} did not play in ${problem.season}, so pick another season.`;
  }
}
