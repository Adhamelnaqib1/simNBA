import { addPlayer, applyMove } from "./moves";
import { isMultiCourt, placePhrase } from "./spots";
import type { Move, MoveGuard, Placement, Place, Zone } from "./types";

/** One undoable change: the placement before it, and what undoing it puts back, in plain words. */
export interface UndoStep {
  readonly placement: Placement;
  readonly undo: string;
}

/**
 * The board's state: where everyone is, the undo steps, and the last message. `serial` counts
 * every message, so the same message said twice is still a new announcement.
 */
export interface BoardState {
  readonly placement: Placement;
  readonly past: readonly UndoStep[];
  readonly message: string;
  readonly serial: number;
}

export interface Step {
  state: BoardState;
  ok: boolean;
}

/** Player names by id, for messages. */
export type Names = ReadonlyMap<number, string>;

export function startBoard(initial: Placement): BoardState {
  return { placement: initial, past: [], message: "", serial: 0 };
}

function say(state: BoardState, message: string): BoardState {
  return { ...state, message, serial: state.serial + 1 };
}

function refused(state: BoardState, reason: string): Step {
  return { state: say(state, reason), ok: false };
}

function sameLists(a: Placement, b: Placement): boolean {
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  return keys.every((key) => {
    const left = a[key] ?? [];
    const right = b[key] ?? [];
    return left.length === right.length && left.every((id, i) => id === right[i]);
  });
}

function nameOf(names: Names, id: number | null | undefined): string {
  if (id === null || id === undefined) return "Nobody";
  return names.get(id) ?? `Player ${id}`;
}

function zoneNamed(zones: readonly Zone[], id: string): Zone | undefined {
  return zones.find((zone) => zone.id === id);
}

/** The player on a spot, or null for an empty spot, a tray, or a place that is not there. */
function occupantOf(zones: readonly Zone[], placement: Placement, to: Place): number | null {
  const zone = zoneNamed(zones, to.zone);
  if (zone?.kind !== "spots") return null;
  return placement[to.zone]?.[to.index] ?? null;
}

/** Says in plain words what a move did. `before` is the placement the move started from. */
function describeMove(zones: readonly Zone[], names: Names, move: Move, before: Placement): string {
  const who = nameOf(names, move.playerId);
  const from = zoneNamed(zones, move.from.zone);
  const to = zoneNamed(zones, move.to.zone);
  if (!from || !to) return `${who} moved.`;
  const multi = isMultiCourt(zones);
  const where = placePhrase(to, move.to.index, multi);
  const occupant = occupantOf(zones, before, move.to);
  if (occupant !== null) {
    if (from.kind === "spots") return `${who} and ${nameOf(names, occupant)} changed places.`;
    const left = placePhrase(from, move.from.index, multi);
    return `${who} moved to ${where}, in place of ${nameOf(names, occupant)}, who is now on ${left}.`;
  }
  return `${who} moved to ${where}.`;
}

/** What undoing a move puts back, in plain words. A swap is undone as a swap. */
function undoMove(zones: readonly Zone[], names: Names, move: Move, before: Placement): string {
  const who = nameOf(names, move.playerId);
  const from = zoneNamed(zones, move.from.zone);
  if (!from) return `${who} is back`;
  const occupant = occupantOf(zones, before, move.to);
  if (occupant !== null) {
    return `${who} and ${nameOf(names, occupant)} changed places back`;
  }
  return `${who} is back on ${placePhrase(from, move.from.index, isMultiCourt(zones))}`;
}

/** One move, with the page's guard first. A refused move leaves the board and its undo steps alone. */
export function stepMove(
  zones: readonly Zone[],
  names: Names,
  state: BoardState,
  move: Move,
  guard?: MoveGuard,
): Step {
  const reason = guard?.(move, occupantOf(zones, state.placement, move.to)) ?? null;
  if (reason) return refused(state, reason);
  const result = applyMove(zones, state.placement, move);
  if (!result.ok) return refused(state, result.reason);
  if (sameLists(result.placement, state.placement)) {
    return { state: say(state, `${nameOf(names, move.playerId)} stays where they are.`), ok: true };
  }
  return {
    state: {
      placement: result.placement,
      past: [...state.past, { placement: state.placement, undo: undoMove(zones, names, move, state.placement) }],
      message: describeMove(zones, names, move, state.placement),
      serial: state.serial + 1,
    },
    ok: true,
  };
}

/** Adds a player who is not on the board. The add is one undo step. */
export function stepAdd(
  zones: readonly Zone[],
  names: Names,
  state: BoardState,
  playerId: number,
  to: Place,
): Step {
  const result = addPlayer(zones, state.placement, playerId, to);
  if (!result.ok) return refused(state, result.reason);
  const zone = zoneNamed(zones, to.zone);
  const where = zone ? placePhrase(zone, to.index, isMultiCourt(zones)) : "the board";
  return {
    state: {
      placement: result.placement,
      past: [...state.past, { placement: state.placement, undo: `${nameOf(names, playerId)} is off the board` }],
      message: `${nameOf(names, playerId)} added to ${where}.`,
      serial: state.serial + 1,
    },
    ok: true,
  };
}

/** Restores the placement before the last change, one step back each time. */
export function stepUndo(state: BoardState): BoardState {
  const previous = state.past[state.past.length - 1];
  if (previous === undefined) return say(state, "Nothing to undo.");
  return {
    placement: previous.placement,
    past: state.past.slice(0, -1),
    message: `Undone. ${previous.undo}.`,
    serial: state.serial + 1,
  };
}

/**
 * Checks a whole placement before the board takes it: only known zones, no player twice, and no
 * more players on a spots zone than it has places. Returns the reason, or null when it is sound.
 */
function problemWith(zones: readonly Zone[], names: Names, placement: Placement): string | null {
  for (const key of Object.keys(placement)) {
    if (!zoneNamed(zones, key)) return `There is no ${key} on this board.`;
  }
  const seen = new Set<number>();
  for (const zone of zones) {
    const list = placement[zone.id] ?? [];
    if (zone.kind === "spots" && list.length > zone.places) {
      return `${zone.label} has ${zone.places} places, not ${list.length}.`;
    }
    for (const id of list) {
      if (id === null) continue;
      if (seen.has(id)) return `${nameOf(names, id)} is on the board twice.`;
      seen.add(id);
    }
  }
  return null;
}

/** Every zone as a list, spots padded with empty places, so the board always shows all of them. */
function padded(zones: readonly Zone[], placement: Placement): Record<string, (number | null)[]> {
  const out: Record<string, (number | null)[]> = {};
  for (const zone of zones) {
    const list = [...(placement[zone.id] ?? [])];
    if (zone.kind === "spots") {
      while (list.length < zone.places) list.push(null);
    }
    out[zone.id] = list;
  }
  return out;
}

/**
 * A starting placement, checked. A bad one leaves the board empty and says why, so a page never
 * shows a placement the rules would not allow.
 */
export function startBoardChecked(zones: readonly Zone[], initial: Placement, names: Names = new Map()): BoardState {
  const problem = problemWith(zones, names, initial);
  if (problem !== null) {
    return { placement: padded(zones, {}), past: [], message: problem, serial: 1 };
  }
  return { placement: padded(zones, initial), past: [], message: "", serial: 0 };
}

/**
 * Sets a whole placement as one undo step. A bad placement is refused and the board stays as it was.
 * `message` is what the board says about the change.
 */
export function stepReplace(
  zones: readonly Zone[],
  state: BoardState,
  placement: Placement,
  message = "",
  names: Names = new Map(),
): Step {
  const problem = problemWith(zones, names, placement);
  if (problem !== null) return refused(state, problem);
  const next = padded(zones, placement);
  if (sameLists(next, state.placement)) return { state: say(state, message), ok: true };
  return {
    state: {
      placement: next,
      past: [...state.past, { placement: state.placement, undo: "The board is as it was before" }],
      message,
      serial: state.serial + 1,
    },
    ok: true,
  };
}
