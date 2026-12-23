/**
 * Pure helpers for the player swap: where the court's places go when one player is going out,
 * and the plain sentences the page shows about the change. The numbers come from the engine.
 */
import type { Position, Slot } from "@/lib/data/types";
import type { Estimate } from "@/lib/results/types";
import { placeByPosition, topFive } from "@/components/pages/team/rosterState";
import { plain } from "@/components/ui/format";
import { joinWords } from "@/components/ui/words";

/** The court for a swap: the five places (a null is an empty place), and the bench in roster order. */
export interface SwapCourt {
  readonly floor: (number | null)[];
  readonly bench: readonly number[];
}

/**
 * The five on the court. The five with the most minutes, except that a player going out who is not
 * among them stands in for the lowest of the five, so that player's place is always on the court. That place
 * is then an empty place, and the one that player stands in for sits on the bench.
 */
export function courtFive(
  slots: readonly Slot[],
  out: number | null,
  posOf: (id: number) => Position | null,
): SwapCourt {
  const top = topFive(slots);
  const onRoster = out !== null && slots.some((s) => s.playerId === out);
  const five = onRoster && out !== null && !top.includes(out) ? [...top.slice(0, -1), out] : top;
  const placed = placeByPosition(five.map((id) => ({ id, pos: posOf(id) })));
  const floor = onRoster && out !== null ? placed.map((id) => (id === out ? null : id)) : placed;
  const bench = slots.map((s) => s.playerId).filter((id) => !five.includes(id));
  return { floor, bench };
}

/** One end of a range, in words: "1.0 worse", "5.2 better", or "0.0". */
function endWords(x: number): string {
  const text = plain(Math.abs(x), 1);
  if (text === "0.0") return text;
  return x > 0 ? `${text} better` : `${text} worse`;
}

/** The change in words, with its likely range: "Better by 2.1, likely between 1.0 worse and 5.2 better." */
export function changeWords(change: Estimate): string {
  const size = plain(Math.abs(change.point), 1);
  const lead = size === "0.0" ? "No change" : change.point > 0 ? `Better by ${size}` : `Worse by ${size}`;
  return `${lead}, likely between ${endWords(change.lo)} and ${endWords(change.hi)}.`;
}

/** Names of the unrated players in the swap, as one sentence, or null when there are none. */
export function unratedSentence(names: readonly string[]): string | null {
  if (names.length === 0) return null;
  if (names.length === 1) return `${names[0]} has no rating yet and counts as 0.`;
  return `${joinWords(names)} have no rating yet and count as 0.`;
}

/** The incoming player takes the minutes of the one going out. */
export function minutesSentence(incoming: string, outgoing: string, minutes: number): string {
  return `${incoming} takes the ${plain(minutes, 1)} minutes of ${outgoing}.`;
}

/**
 * Checks a shared swap link against the team it names: the one going out must be on the team, and
 * the one coming in must not be. A part that fails comes back as null, so the page can say which
 * part was left out.
 */
export function checkSwapLink(
  out: number | null,
  incoming: number | null,
  onTeam: ReadonlySet<number>,
): { readonly out: number | null; readonly incoming: number | null } {
  return {
    out: out === null || onTeam.has(out) ? out : null,
    incoming: incoming === null || !onTeam.has(incoming) ? incoming : null,
  };
}
