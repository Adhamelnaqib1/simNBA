import type { Slot } from "@/lib/data/types";
import { replaceSlots, setMinutes } from "@/lib/state/minutes";
import type { TradeState } from "@/lib/state/url";

/** One side of a trade: team a or team b. */
export type TradeTeam = "a" | "b";

/** The rosters a trade starts from (see pageRosters). null: the team is not chosen or not in the export. */
export interface TradeRosters {
  readonly a: readonly Slot[] | null;
  readonly b: readonly Slot[] | null;
}

/**
 * One team's minutes after the trade. Incoming players take the minutes the outgoing players gave up,
 * in order. Then each entry of `trade.minutes` is applied in the order it was made, so a later setting
 * wins over an earlier one; the other players share the difference. Only the team's total is fixed.
 */
export function minutesAfterTrade(rosters: TradeRosters, trade: TradeState, side: TradeTeam): Slot[] {
  const roster = side === "a" ? rosters.a : rosters.b;
  if (roster === null) return [];
  const outgoing = side === "a" ? trade.aOut : trade.bOut;
  const incoming = side === "a" ? trade.bOut : trade.aOut;
  const onTeam = new Set(roster.map((s) => s.playerId));
  const leaving = outgoing.filter((id) => onTeam.has(id));
  const joining = incoming.filter((id) => !onTeam.has(id));
  let slots = replaceSlots(roster, leaving, joining).slots;
  for (const setting of trade.minutes) {
    if (slots.some((s) => s.playerId === setting.playerId)) {
      slots = setMinutes(slots, setting.playerId, setting.minutes).slots;
    }
  }
  return slots;
}
