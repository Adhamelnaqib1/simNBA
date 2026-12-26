/**
 * The team builder's state and its pure rules: where each player stands on the board, who is on
 * the floor, and how minutes move when a player moves, joins or leaves. No model maths here: the
 * ratings come from the engine. Every step returns a new state; nothing is changed in place.
 */
import { applyMove } from "@/components/board/moves";
import { FIVE_SPOTS, placePhrase } from "@/components/board/spots";
import type { Move, Placement, Zone } from "@/components/board/types";
import { plain, signed } from "@/components/ui/format";
import type { FieldFile, FieldPoint, Position, SeasonTeam, Slot, Team, TeamsFile } from "@/lib/data/types";
import { addSlot, removeSlot, setMinutes } from "@/lib/state/minutes";

export const FLOOR: Zone = { id: "floor", kind: "spots", label: "Floor", phrase: "the floor", places: 5 };
export const BENCH: Zone = { id: "bench", kind: "tray", label: "Bench", phrase: "the bench" };
export const ZONES: readonly Zone[] = [FLOOR, BENCH];

/** Minutes that move by less than this are not a change worth showing. */
const SHOWN_CHANGE = 0.05;
/** The rim of the court drawing (see spots.ts): where the centre is nearest to. */
const RIM = { x: 250, y: 52.5 };

/** The words for the last change: the sentence, and the minutes each player gained or lost. */
export interface Note {
  readonly message: string;
  readonly deltas: Readonly<Record<number, number>>;
}

/** The whole state of the team: the team, its minutes, and where everyone stands on the board. */
export interface RosterState {
  readonly team: number;
  /** The season the team is from. Its roster and minutes are that season's. */
  readonly season: string;
  readonly slots: readonly Slot[];
  readonly placement: Placement;
  readonly note: Note;
}

export type Step = { readonly ok: true; readonly state: RosterState } | { readonly ok: false; readonly reason: string };

/** How far from the basket each position plays. A layout rule for the first placement only. */
function bigness(pos: Position | null): number {
  if (pos === null) return 2;
  if (pos === "C") return 3;
  if (pos === "C-F" || pos === "F-C") return 2.5;
  if (pos === "F") return 2;
  if (pos === "G-F" || pos === "F-G") return 1.5;
  return 1;
}

/** The five places, nearest the rim first. */
const SPOTS_BY_RIM = FIVE_SPOTS.map((_, index) => index).sort((a, b) => {
  const distance = (i: number): number => {
    const spot = FIVE_SPOTS[i];
    return spot === undefined ? Infinity : Math.hypot(spot.x - RIM.x, spot.y - RIM.y);
  };
  return distance(a) - distance(b) || a - b;
});

/**
 * Places up to five players on the five places: the biggest on the places nearest the rim, the
 * guards on the outside. Equal players keep the order they were given in, so the result is stable.
 */
export function placeByPosition(players: readonly { id: number; pos: Position | null }[]): (number | null)[] {
  const spots: (number | null)[] = [null, null, null, null, null];
  const ordered = players
    .map((player, order) => ({ player, order }))
    .sort((a, b) => bigness(b.player.pos) - bigness(a.player.pos) || a.order - b.order);
  ordered.slice(0, FIVE_SPOTS.length).forEach(({ player }, rank) => {
    const spot = SPOTS_BY_RIM[rank];
    if (spot !== undefined) spots[spot] = player.id;
  });
  return spots;
}

/** The five players with the most minutes, earlier in the roster first on a tie. */
export function topFive(slots: readonly Slot[]): number[] {
  return slots
    .map((slot, order) => ({ slot, order }))
    .sort((a, b) => b.slot.minutes - a.slot.minutes || a.order - b.order)
    .slice(0, FIVE_SPOTS.length)
    .map(({ slot }) => slot.playerId);
}

/**
 * Where everyone stands. With floor ids (from a shared link) those players start on the floor;
 * otherwise the top five by minutes do. The rest go to the bench in roster order.
 */
export function startingPlacement(
  slots: readonly Slot[],
  posOf: (id: number) => Position | null,
  floorIds: readonly number[],
): Placement {
  const chosen =
    floorIds.length > 0
      ? floorIds.filter((id) => slots.some((s) => s.playerId === id)).slice(0, FIVE_SPOTS.length)
      : topFive(slots);
  const floor = placeByPosition(chosen.map((id) => ({ id, pos: posOf(id) })));
  const bench = slots.map((s) => s.playerId).filter((id) => !chosen.includes(id));
  return { [FLOOR.id]: floor, [BENCH.id]: bench };
}

/** The ids on the floor, in place order, with the empty places left out. */
export function floorIds(state: RosterState): number[] {
  return (state.placement[FLOOR.id] ?? []).filter((id): id is number => id !== null);
}

function minutesOf(slots: readonly Slot[], id: number): number {
  return slots.find((s) => s.playerId === id)?.minutes ?? 0;
}

/** The minutes each player gained or lost between two rosters, where it is worth showing. */
function changesOf(before: readonly Slot[], after: readonly Slot[]): Record<number, number> {
  const deltas: Record<number, number> = {};
  for (const slot of after) {
    const was = before.find((s) => s.playerId === slot.playerId);
    if (was === undefined) continue;
    const change = slot.minutes - was.minutes;
    if (Math.abs(change) > SHOWN_CHANGE) deltas[slot.playerId] = change;
  }
  return deltas;
}

/** The two players trade minutes; everyone else keeps theirs. */
function swapMinutes(slots: readonly Slot[], a: number, b: number): Slot[] {
  const minutesA = minutesOf(slots, a);
  const minutesB = minutesOf(slots, b);
  return slots.map((slot) => {
    if (slot.playerId === a) return { playerId: a, minutes: minutesB };
    if (slot.playerId === b) return { playerId: b, minutes: minutesA };
    return slot;
  });
}

/** The player on a place of a court, or null for an empty place or a bench. */
function occupantAt(placement: Placement, zoneId: string, index: number): number | null {
  const zone = ZONES.find((z) => z.id === zoneId);
  if (zone?.kind !== "spots") return null;
  return placement[zoneId]?.[index] ?? null;
}

function zoneNamed(id: string): Zone {
  const zone = ZONES.find((z) => z.id === id);
  if (zone === undefined) throw new RangeError(`No board zone ${id}.`);
  return zone;
}

/**
 * A move on the board. A bench player and a floor player who change places trade minutes; two on
 * the floor swapping, a reorder, or a move to an empty place change none.
 */
export function moveStep(state: RosterState, move: Move, nameOf: (id: number) => string): Step {
  const result = applyMove(ZONES, state.placement, move);
  if (!result.ok) return { ok: false, reason: result.reason };
  const occupant = occupantAt(state.placement, move.to.zone, move.to.index);
  const mover = nameOf(move.playerId);
  if (occupant !== null && move.to.zone === FLOOR.id && move.from.zone !== move.to.zone) {
    const slots = swapMinutes(state.slots, move.playerId, occupant);
    return {
      ok: true,
      state: {
        ...state,
        slots,
        placement: result.placement,
        note: {
          message: `${mover} and ${nameOf(occupant)} trade places and minutes.`,
          deltas: changesOf(state.slots, slots),
        },
      },
    };
  }
  const message =
    occupant === null
      ? `${mover} moves to ${placePhrase(zoneNamed(move.to.zone), move.to.index, false)}.`
      : `${mover} and ${nameOf(occupant)} swap places.`;
  return {
    ok: true,
    state: { ...state, placement: result.placement, note: { message, deltas: {} } },
  };
}

/**
 * Adds a player with these minutes: to the floor at `spot` when given (an empty place), otherwise
 * to the bench. The others make room for that player, so the team stays at 240.
 */
export function addStep(
  state: RosterState,
  playerId: number,
  minutes: number,
  spot: number | null,
  name: string,
): Step {
  if (state.slots.some((s) => s.playerId === playerId)) {
    return { ok: false, reason: `${name} is already on this team.` };
  }
  const floor = [...(state.placement[FLOOR.id] ?? [])];
  if (spot !== null && floor[spot] !== null) {
    return { ok: false, reason: "That place already has a player." };
  }
  const change = addSlot(state.slots, playerId, minutes);
  const bench = [...(state.placement[BENCH.id] ?? [])];
  if (spot !== null) floor[spot] = playerId;
  else bench.push(playerId);
  const where = spot === null ? "the bench" : "the floor";
  // The minutes the player really has: addSlot can raise a new player to fill a team that has room.
  const real = minutesOf(change.slots, playerId);
  const message =
    real === 0
      ? `${name} joins with 0 minutes. Set the minutes below.`
      : `${name} joins ${where} with ${plain(real, 1)} minutes.`;
  return {
    ok: true,
    state: {
      team: state.team,
      season: state.season,
      slots: change.slots,
      placement: { [FLOOR.id]: floor, [BENCH.id]: bench },
      note: { message, deltas: changesOf(state.slots, change.slots) },
    },
  };
}

/** Takes a player off the team; the others share that player's minutes, so the team stays at 240. */
export function removeStep(state: RosterState, playerId: number, name: string): RosterState {
  const change = removeSlot(state.slots, playerId);
  return {
    team: state.team,
    season: state.season,
    slots: change.slots,
    placement: {
      [FLOOR.id]: (state.placement[FLOOR.id] ?? []).map((id) => (id === playerId ? null : id)),
      [BENCH.id]: (state.placement[BENCH.id] ?? []).filter((id) => id !== playerId),
    },
    note: { message: `${name} is off the team.`, deltas: changesOf(state.slots, change.slots) },
  };
}

/** Sets one player's minutes; the others share the difference, so the team stays at 240. */
export function setMinutesStep(state: RosterState, playerId: number, minutes: number, name: string): RosterState {
  const change = setMinutes(state.slots, playerId, minutes);
  const now = minutesOf(change.slots, playerId);
  return {
    ...state,
    slots: change.slots,
    note: {
      message: `${name} now plays ${plain(now, 1)} minutes.`,
      deltas: changesOf(state.slots, change.slots),
    },
  };
}

/** The roster as a team has it in teams.json: the same players, with the same minutes. */
export function isRealRoster(slots: readonly Slot[], team: Team): boolean {
  if (slots.length !== team.roster.length) return false;
  return team.roster.every((real) => {
    const mine = slots.find((s) => s.playerId === real.playerId);
    return mine !== undefined && Math.abs(mine.minutes - real.minutes) <= SHOWN_CHANGE;
  });
}

/** True when the state is the team as it was opened: the real roster and the same five on the floor. */
export function untouched(state: RosterState, team: Team): boolean {
  if (!isRealRoster(state.slots, team)) return false;
  const realFloor = new Set(topFive(team.roster));
  const floor = floorIds(state);
  return floor.length === realFloor.size && floor.every((id) => realFloor.has(id));
}

/**
 * The team the first visit opens and its season: the best net rating of the newest season in
 * field.json that holds a team of teams.json. Null when field.json has no such season.
 */
export function firstVisitPick(field: FieldFile, teams: TeamsFile): { season: string; teamId: number } | null {
  const known = new Set(teams.teams.map((t) => t.id));
  const seasons = field.seasons.filter((s) => known.has(s.teamId));
  let newest = "";
  for (const point of seasons) if (point.season > newest) newest = point.season;
  let best: FieldPoint | null = null;
  for (const point of seasons) {
    if (point.season === newest && (best === null || point.net > best.net)) best = point;
  }
  return best === null ? null : { season: best.season, teamId: best.teamId };
}

/** One sentence on what the team really did in a season, or null when field.json has no such season. */
export function realNetSentence(field: FieldFile, season: string, team: Team): string | null {
  const point = field.seasons.find((s) => s.season === season && s.teamId === team.id);
  if (point === undefined) return null;
  return `In ${season} this team was really ${signed(point.net, 1)}.`;
}

/** The team as the address holds it: the team, the season it is from, its minutes and its floor. */
export interface EditorState {
  readonly team: number;
  readonly season: string;
  readonly slots: Slot[];
  readonly floor: number[];
}

/** The editor's whole state as the address and the page see it. */
export interface EditorView {
  readonly state: EditorState;
  /** The team of the state's season, or undefined when that season has no such team. */
  readonly team: SeasonTeam | undefined;
  /** True when the roster is that season's real one. */
  readonly real: boolean;
  /** True when nothing has changed since the team was opened. */
  readonly untouched: boolean;
  /** The teams of the state's season, as they were given to the editor. */
  readonly teams: readonly SeasonTeam[];
  /** Where everyone stands: each floor place (null when empty) and the bench in its order. */
  readonly placement: Placement;
}

/** The view of a roster, given the teams of its season. */
export function viewOf(roster: RosterState, teams: readonly SeasonTeam[]): EditorView {
  const team = teams.find((t) => t.id === roster.team);
  return {
    state: { team: roster.team, season: roster.season, slots: [...roster.slots], floor: floorIds(roster) },
    team,
    real: team !== undefined && isRealRoster(roster.slots, team),
    untouched: team !== undefined && untouched(roster, team),
    teams,
    placement: roster.placement,
  };
}

/** The roster a view stands for, with no note: a page rebuilds an editor from its last view with this. */
export function reopenRoster(view: EditorView): RosterState {
  return {
    team: view.state.team,
    season: view.state.season,
    slots: [...view.state.slots],
    placement: view.placement,
    note: { message: "", deltas: {} },
  };
}

/** The key an answer is held under starts with its season and team: another year of the same franchise is another key. */
export function answerPrefix(state: { readonly season: string; readonly team: number }): string {
  return `${state.season}|${state.team}|`;
}

/** Whether two rosters are the same team, season, minutes and places. The note is not part of it. */
export function sameRoster(a: RosterState, b: RosterState): boolean {
  if (a.team !== b.team || a.season !== b.season) return false;
  if (JSON.stringify(a.slots) !== JSON.stringify(b.slots)) return false;
  return ZONES.every((zone) => JSON.stringify(a.placement[zone.id] ?? []) === JSON.stringify(b.placement[zone.id] ?? []));
}

/** The sentence about the five on the floor, or null when there are not five to describe. */
export function fiveSentence(usage: { readonly total: number; readonly effect: number } | null): string | null {
  if (usage === null) return null;
  const percent = Math.round(usage.total * 100);
  const lead = `The five on the floor would use ${percent}% of the ball together.`;
  // A total that rounds to 100% needs no second sentence: there is nothing to bring to 100%.
  // Usage comes from box scores, so the sentence says where the ball count came from.
  const source = "Usage is from box scores.";
  if (percent === 100) return `${lead} ${source}`;
  const change =
    Math.abs(usage.effect) < SHOWN_CHANGE
      ? "Bringing that to 100% changes almost nothing."
      : usage.effect < 0
        ? `Bringing that to 100% costs about ${plain(-usage.effect, 1)} points per 100 possessions.`
        : `Bringing that to 100% adds about ${plain(usage.effect, 1)} points per 100 possessions.`;
  return `${lead} ${change} This is not in the rating above. ${source}`;
}
