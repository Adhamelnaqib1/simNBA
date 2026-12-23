import type { Move, Zone } from "@/components/board";

export type TradeSide = "a" | "b";

/** The six zones of the trade lab: each team's court and bench, and the two lane trays between them. */
export type TradeZones = readonly [Zone, Zone, Zone, Zone, Zone, Zone];

/** The zone ids a team's players can stand in on its own side. */
const HOME_ZONES: Readonly<Record<TradeSide, readonly string[]>> = {
  a: ["a-floor", "a-bench"],
  b: ["b-floor", "b-bench"],
};

/** The lane tray a team's players leave for: "to-b" holds what team a gives to team b. */
const LANE_OF: Readonly<Record<TradeSide, string>> = { a: "to-b", b: "to-a" };

export const SEND_REFUSED = "Send players to the lane tray of the other team.";
export const BACK_REFUSED = "Players go back to their own team's bench or an empty place on the court.";
export const TAKEN_REFUSED = "Pick an empty place on the court.";

/** The zones of the trade lab: a court and a bench for each team, the lane trays between them. */
export function tradeZones(aName: string, bName: string): TradeZones {
  return [
    { id: "a-floor", kind: "spots", label: aName, phrase: aName, places: 5 },
    { id: "a-bench", kind: "tray", label: `${aName} bench`, phrase: `the bench of ${aName}` },
    { id: "to-b", kind: "tray", label: `To ${bName}`, phrase: `the lane to ${bName}` },
    { id: "to-a", kind: "tray", label: `To ${aName}`, phrase: `the lane to ${aName}` },
    { id: "b-floor", kind: "spots", label: bName, phrase: bName, places: 5 },
    { id: "b-bench", kind: "tray", label: `${bName} bench`, phrase: `the bench of ${bName}` },
  ];
}

/** The team whose player a zone holds, or null for a zone that is not in the lab. */
function homeOf(zoneId: string): TradeSide | null {
  if (HOME_ZONES.a.includes(zoneId) || zoneId === "to-b") return "a";
  if (HOME_ZONES.b.includes(zoneId) || zoneId === "to-a") return "b";
  return null;
}

/**
 * Whether a move is allowed. A player leaves the team only for the lane tray of the other team, and
 * comes back only to the bench of that team or to an empty place on its court. Everything else is
 * refused with the reason. `occupant` is the player in the place the move goes to, or null.
 */
export function tradeRule(move: Move, occupant: number | null): string | null {
  const from = move.from.zone;
  const to = move.to.zone;
  const side = homeOf(from);
  if (side === null) return "That place is not on this board.";
  if (from === LANE_OF[side]) {
    if (HOME_ZONES[side].includes(to)) {
      if (to.endsWith("floor") && occupant !== null) return TAKEN_REFUSED;
      return null;
    }
    return BACK_REFUSED;
  }
  return to === LANE_OF[side] ? null : SEND_REFUSED;
}
