import type { Position } from "@/lib/data/types";

/** A player as the placement needs one: an id and a position, null when the position is unknown. */
export interface PositionedPlayer {
  readonly id: number;
  readonly pos: Position | null;
}

/**
 * The five places of a half court, by index into FIVE_SPOTS: 0 top, 1 right wing, 2 right block,
 * 3 left wing, 4 right corner. Each position lists its places in the order it prefers them:
 * centres near the rim, guards outside.
 */
const PREFERRED: Record<"C" | "F" | "G", readonly number[]> = {
  C: [2, 0, 1, 3, 4],
  F: [1, 3, 2, 4, 0],
  G: [0, 4, 3, 1, 2],
};
const ANY_ORDER: readonly number[] = [0, 1, 2, 3, 4];

/** The first letter of a position decides the places: "G-F" plays as a guard. */
function preferenceOf(pos: Position | null): readonly number[] {
  if (pos === null) return ANY_ORDER;
  const first = pos.charAt(0);
  return first === "C" || first === "F" || first === "G" ? PREFERRED[first] : ANY_ORDER;
}

/**
 * Places up to five players on the court. Each takes the first free place for the player's position, in the
 * order the players are given (the order of minutes). A place no one takes is null.
 */
export function orderByPosition(players: readonly PositionedPlayer[]): (number | null)[] {
  const five: (number | null)[] = [null, null, null, null, null];
  for (const player of players.slice(0, 5)) {
    const place = preferenceOf(player.pos).find((index) => five[index] === null);
    if (place !== undefined) five[place] = player.id;
  }
  return five;
}
