import { addPlayer, applyMove } from "./moves";
import { placeName } from "./spots";
import type { Move, MoveGuard, Placement, Place, Zone } from "./types";

/** The board's state: where everyone is, the placements to go back to, and the last message. */
export interface BoardState {
  readonly placement: Placement;
  readonly past: readonly Placement[];
  readonly message: string;
}

export interface Step {
  state: BoardState;
  ok: boolean;
}

/** Player names by id, for messages. */
export type Names = ReadonlyMap<number, string>;

export function startBoard(initial: Placement): BoardState {
  return { placement: initial, past: [], message: "" };
}

function refused(state: BoardState, reason: string): Step {
  return { state: { ...state, message: reason }, ok: false };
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

/** A place as a sentence needs it: "the left wing", "the bench". */
function placePhrase(zone: Zone, index: number): string {
  return `the ${placeName(zone.kind, zone.label, index).toLowerCase()}`;
}

/** Says in plain words what a move did. `before` is the placement the move started from. */
function describeMove(zones: readonly Zone[], names: Names, move: Move, before: Placement): string {
  const who = nameOf(names, move.playerId);
  const from = zoneNamed(zones, move.from.zone);
  const to = zoneNamed(zones, move.to.zone);
  if (!from || !to) return `${who} moved.`;
  const where = placePhrase(to, move.to.index);
  const occupant = to.kind === "spots" ? (before[to.id]?.[move.to.index] ?? null) : null;
  if (occupant !== null) {
    if (from.kind === "spots") return `${who} and ${nameOf(names, occupant)} changed places.`;
    const left = placePhrase(from, move.from.index);
    return `${who} moved to ${where}, in place of ${nameOf(names, occupant)}, who is now on ${left}.`;
  }
  return `${who} moved to ${where}.`;
}

/** One move, with the page's guard first. A refused move leaves the board and its undo steps alone. */
export function stepMove(
  zones: readonly Zone[],
  names: Names,
  state: BoardState,
  move: Move,
  guard?: MoveGuard,
): Step {
  const reason = guard?.(move) ?? null;
  if (reason) return refused(state, reason);
  const result = applyMove(zones, state.placement, move);
  if (!result.ok) return refused(state, result.reason);
  if (sameLists(result.placement, state.placement)) {
    return { state: { ...state, message: `${nameOf(names, move.playerId)} stays where they are.` }, ok: true };
  }
  return {
    state: {
      placement: result.placement,
      past: [...state.past, state.placement],
      message: describeMove(zones, names, move, state.placement),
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
  const where = zone ? placePhrase(zone, to.index) : "the board";
  return {
    state: {
      placement: result.placement,
      past: [...state.past, state.placement],
      message: `${nameOf(names, playerId)} added to ${where}.`,
    },
    ok: true,
  };
}

/** Restores the placement before the last change, one step back each time. */
export function stepUndo(state: BoardState): BoardState {
  const previous = state.past[state.past.length - 1];
  if (previous === undefined) return { ...state, message: "Nothing to undo." };
  return { placement: previous, past: state.past.slice(0, -1), message: "Undid the last move." };
}

/** Sets a whole placement as one undo step. Nothing happens when it is the same placement. */
export function stepReplace(state: BoardState, placement: Placement): BoardState {
  if (sameLists(placement, state.placement)) return state;
  return { placement, past: [...state.past, state.placement], message: "" };
}
