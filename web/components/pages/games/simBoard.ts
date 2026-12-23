import type { Move, Placement, Zone } from "@/components/board";
import { orderByPosition } from "@/components/pages/games/lineup";
import type { Position, Slot } from "@/lib/data/types";

export type SimSide = "home" | "away";

export const SIM_REFUSED_ACROSS = "Trades are made in the Trade lab.";

/** The four zones of the simulator's boards: home floor, home bench, away floor, away bench. */
export type SimZones = readonly [Zone, Zone, Zone, Zone];

/** The zones of the simulator's two boards: each side has a court of five and a bench tray. */
export function simZones(homeName: string, awayName: string): SimZones {
  return [
    { id: "home-floor", kind: "spots", label: homeName, phrase: homeName, places: 5 },
    { id: "home-bench", kind: "tray", label: `${homeName} bench`, phrase: `the bench of ${homeName}` },
    { id: "away-floor", kind: "spots", label: awayName, phrase: awayName, places: 5 },
    { id: "away-bench", kind: "tray", label: `${awayName} bench`, phrase: `the bench of ${awayName}` },
  ];
}

/** The side a zone belongs to: the part of its id before the dash. */
function sideOf(zoneId: string): SimSide | null {
  if (zoneId.startsWith("home-")) return "home";
  if (zoneId.startsWith("away-")) return "away";
  return null;
}

/**
 * Whether a move is allowed on the simulator's boards. A player stays on his own team, so the only
 * refusal is a move across the two sides; everything else (a bench player onto the floor, a
 * starter to the bench, moves to or from an empty place) is allowed, as on the team builder.
 */
export function simRule(move: Move): string | null {
  const from = sideOf(move.from.zone);
  const to = sideOf(move.to.zone);
  if (from === null || to === null || from !== to) return SIM_REFUSED_ACROSS;
  return null;
}

/** One side's starting layout: the five with the most minutes on the floor, the rest on the bench. */
export interface SideLayout {
  readonly floor: (number | null)[];
  readonly bench: number[];
}

/**
 * Lays one side out from its minutes. Roster order is by minutes (largest first, earlier slot on
 * a tie), so the five with the most minutes start on the floor and each is placed by position.
 */
export function simLayout(slots: readonly Slot[], positions: ReadonlyMap<number, Position | null>): SideLayout {
  const ranked = [...slots].sort((a, b) => b.minutes - a.minutes);
  const floorPlayers = ranked.slice(0, 5).map((s) => ({ id: s.playerId, pos: positions.get(s.playerId) ?? null }));
  return {
    floor: orderByPosition(floorPlayers),
    bench: ranked.slice(5).map((s) => s.playerId),
  };
}

/** The ids on a side's floor after a placement, without the empty places. */
function floorIds(placement: Placement, side: SimSide): number[] {
  return (placement[`${side}-floor`] ?? []).filter((id): id is number => id !== null);
}

/**
 * The minutes after a placement change. When one bench player and one floor player of a side
 * change places, they trade minutes, so the one who starts gets the minutes of the one who sat.
 * A move to or from an empty place changes no minutes, and nothing else does.
 */
export function minutesAfterMove(
  before: Placement,
  after: Placement,
  slots: readonly Slot[],
  side: SimSide,
): Slot[] {
  const was = new Set(floorIds(before, side));
  const now = new Set(floorIds(after, side));
  const entering = [...now].filter((id) => !was.has(id));
  const leaving = [...was].filter((id) => !now.has(id));
  const [inId, outId] = [entering[0], leaving[0]];
  if (entering.length !== 1 || leaving.length !== 1 || inId === undefined || outId === undefined) {
    return [...slots];
  }
  const minutesOf = (id: number): number => slots.find((s) => s.playerId === id)?.minutes ?? 0;
  const incoming = minutesOf(inId);
  const outgoing = minutesOf(outId);
  return slots.map((s) => {
    if (s.playerId === inId) return { playerId: s.playerId, minutes: outgoing };
    if (s.playerId === outId) return { playerId: s.playerId, minutes: incoming };
    return s;
  });
}
