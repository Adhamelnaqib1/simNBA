import type { FirstVisit } from "@/components/pages/games/firstVisit";
import type { Decoded, TradeState } from "@/lib/state/url";

/** Whether the address names a team: a part `a` or `b`, even one that does not check, counts. */
export function namesTeam(search: string): boolean {
  const params = new URLSearchParams(search);
  return params.has("a") || params.has("b");
}

/**
 * The trade lab opens with the first-visit teams when the address names no team. Nobody is traded
 * either way: the players a link sends are kept as the link has them.
 */
export function openingTrade(
  decoded: Decoded<TradeState>,
  search: string,
  defaults: FirstVisit | null,
): Decoded<TradeState> {
  if (defaults === null || namesTeam(search)) return decoded;
  return { ...decoded, state: { ...decoded.state, a: defaults.homeId, b: defaults.awayId } };
}

/** Whether the lab is showing the first-visit teams, so the address must stay bare until a change. */
export function opensOnDefaults(search: string, defaults: FirstVisit | null): boolean {
  return defaults !== null && !namesTeam(search);
}
