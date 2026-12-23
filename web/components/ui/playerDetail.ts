import type { Player } from "@/lib/data/types";

/**
 * The detail line for a player in a list: the position, and "no rating" when there is none. Kept
 * out of the client components so a server page can call it.
 */
export function playerDetail(player: Player): string {
  const position = player.pos ?? "no position";
  return player.draw === null ? `${position}, no rating` : position;
}
