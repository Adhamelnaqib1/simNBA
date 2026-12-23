import type { MoveResult, Move, Placement, Place, Zone } from "./types";

const NOT_ON_BOARD = "That place is not on this board.";

function zoneOf(zones: readonly Zone[], id: string): Zone | undefined {
  return zones.find((zone) => zone.id === id);
}

/** Places in a zone: spots have a fixed count, a tray may take one more than it holds (the end). */
function isPlaceInZone(zone: Zone, list: readonly (number | null)[], index: number): boolean {
  if (!Number.isInteger(index) || index < 0) return false;
  return zone.kind === "spots" ? index < list.length : index <= list.length;
}

function findPlayer(placement: Placement, playerId: number): boolean {
  return Object.values(placement).some((list) => list.includes(playerId));
}

function refuse(reason: string): MoveResult {
  return { ok: false, reason };
}

/** Copies every list so a move never changes the placement it was given. */
function copy(placement: Placement): Record<string, (number | null)[]> {
  const next: Record<string, (number | null)[]> = {};
  for (const [id, list] of Object.entries(placement)) next[id] = [...list];
  return next;
}

/** Checks the place a move starts from and the place it goes to. */
function checkMove(zones: readonly Zone[], placement: Placement, move: Move): string | null {
  const from = zoneOf(zones, move.from.zone);
  const to = zoneOf(zones, move.to.zone);
  const fromList = placement[move.from.zone];
  const toList = placement[move.to.zone];
  if (!from || !to || !fromList || !toList) return NOT_ON_BOARD;
  if (!isPlaceInZone(from, fromList, move.from.index)) return NOT_ON_BOARD;
  if (!isPlaceInZone(to, toList, move.to.index)) return NOT_ON_BOARD;
  if (fromList[move.from.index] !== move.playerId) {
    return findPlayer(placement, move.playerId)
      ? "That player is not in that place."
      : "That player is not on this board.";
  }
  return null;
}

/**
 * Applies one move. A spot to an empty spot moves the player. A taken spot swaps the two.
 * A tray takes the player at its index (no one is pushed off), so a spot player moved to the
 * tray leaves that spot empty. A tray player moved onto a taken spot swaps with that spot's player,
 * who takes the tray place the mover left. Moves inside one tray remove the player, then insert
 * the player at the index, clamped to the end. Pure: the placement given is never changed.
 */
export function applyMove(zones: readonly Zone[], placement: Placement, move: Move): MoveResult {
  const problem = checkMove(zones, placement, move);
  if (problem !== null) return refuse(problem);
  if (move.from.zone === move.to.zone && move.from.index === move.to.index) {
    return { ok: true, placement };
  }
  const from = zoneOf(zones, move.from.zone);
  const to = zoneOf(zones, move.to.zone);
  if (!from || !to) return refuse(NOT_ON_BOARD);
  const next = copy(placement);
  takeOut(next, from, move.from);
  // Once the player is taken out of a tray, the places after that player move up one. A drop that means
  // "before X" moving forward in the same tray must land one place earlier.
  const sameTray = from.kind === "tray" && from.id === to.id;
  const target = sameTray && move.to.index > move.from.index ? { ...move.to, index: move.to.index - 1 } : move.to;
  putIn(next, from, to, target, move.playerId, move.from.index);
  return { ok: true, placement: next };
}

/** Removes the player from that place. A spot empties; a tray closes the gap. */
function takeOut(next: Record<string, (number | null)[]>, zone: Zone, place: Place): void {
  const list = next[zone.id];
  if (!list) return;
  if (zone.kind === "spots") list[place.index] = null;
  else list.splice(place.index, 1);
}

/**
 * Puts the player in the target place. A taken spot hands its player to the mover's origin:
 * the spot the mover left, or the tray place the mover left, so the swap keeps everyone on the board.
 */
function putIn(
  next: Record<string, (number | null)[]>,
  origin: Zone,
  to: Zone,
  target: Place,
  playerId: number,
  originIndex: number = -1,
): void {
  const list = next[to.id];
  if (!list) return;
  if (to.kind === "tray") {
    list.splice(Math.min(target.index, list.length), 0, playerId);
    return;
  }
  const occupant = list[target.index] ?? null;
  list[target.index] = playerId;
  if (occupant === null) return;
  const originList = next[origin.id];
  if (!originList) return;
  if (origin.kind === "spots") originList[originIndex] = occupant;
  else originList.splice(originIndex, 0, occupant);
}

/**
 * Adds a player who is not on the board yet. A player already anywhere on the board is refused,
 * and so is a taken spot: adding there would push its player off the board with no place to go.
 */
export function addPlayer(
  zones: readonly Zone[],
  placement: Placement,
  playerId: number,
  to: Place,
): MoveResult {
  if (findPlayer(placement, playerId)) {
    return refuse("That player is already on this board, and cannot be added twice.");
  }
  const zone = zoneOf(zones, to.zone);
  const list = placement[to.zone];
  if (!zone || !list || !isPlaceInZone(zone, list, to.index)) return refuse(NOT_ON_BOARD);
  if (zone.kind === "spots" && list[to.index] !== null) {
    return refuse("That spot already has a player. Move that player off first.");
  }
  const next = copy(placement);
  putIn(next, zone, zone, to, playerId);
  return { ok: true, placement: next };
}
