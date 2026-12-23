import type { Player } from "@/lib/data/types";

/**
 * The detail line for a player in a list: the position, and "no rating" when there is none. A
 * name that more than one listed player has says "no position listed" for a missing position, so
 * the two rows read differently. Kept out of the client components so a server page can call it.
 */
export function playerDetail(player: Player, nameIsShared = false): string {
  const position = player.pos ?? (nameIsShared ? "no position listed" : "no position");
  return player.draw === null ? `${position}, no rating` : position;
}

/** The names that two or more of the given players have. */
export function sharedNames(players: readonly Player[]): ReadonlySet<string> {
  const seen = new Set<string>();
  const shared = new Set<string>();
  for (const player of players) {
    if (seen.has(player.name)) shared.add(player.name);
    seen.add(player.name);
  }
  return shared;
}
