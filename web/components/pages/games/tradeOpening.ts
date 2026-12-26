import type { FirstVisit } from "@/components/pages/games/firstVisit";
import { NEEDS_BOTH_TEAMS_TEXT, type TradeHistory } from "@/components/pages/games/tradeState";
import type { Decoded, TradeState } from "@/lib/state/url";

/** The trade nobody has made: the address stays bare for it. */
export const BARE_TRADE: TradeState = { a: null, b: null, aOut: [], bOut: [], minutes: [] };

/** Whether the address names a team: a part `a` or `b`, even one that does not check, counts. */
export function namesTeam(search: string): boolean {
  const params = new URLSearchParams(search);
  return params.has("a") || params.has("b");
}

/**
 * The trade lab opens with the first-visit teams when the address names no team. Nobody is traded
 * either way: players and minutes a link sends without a team are left out, with one sentence.
 */
export function openingTrade(
  decoded: Decoded<TradeState>,
  search: string,
  defaults: FirstVisit | null,
): Decoded<TradeState> {
  if (defaults === null || namesTeam(search)) return decoded;
  const { aOut, bOut, minutes } = decoded.state;
  const sent = aOut.length + bOut.length + minutes.length > 0;
  const dropped = sent ? [...decoded.dropped, { text: NEEDS_BOTH_TEAMS_TEXT, playerId: null }] : decoded.dropped;
  return {
    state: { a: defaults.homeId, b: defaults.awayId, aOut: [], bOut: [], minutes: [] },
    dropped,
  };
}

/** Whether the lab is showing the first-visit teams, so the address must stay bare until a change. */
export function opensOnDefaults(search: string, defaults: FirstVisit | null): boolean {
  return defaults !== null && !namesTeam(search);
}

/**
 * The trade the address holds. While the lab opens on its first-visit teams and nothing has changed,
 * that is the bare trade. A slider still moving (`open`) counts as a change, so it is written at once.
 */
export function addressTrade(history: TradeHistory, onDefaults: boolean): TradeState {
  const bare = onDefaults && history.past.length === 0 && history.open === null;
  return bare ? BARE_TRADE : history.now.trade;
}
