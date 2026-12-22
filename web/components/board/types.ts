import type { Position } from "@/lib/data/types";

/** One player as the board shows him. `pos` is null when the position is not known. */
export interface BoardPlayer {
  id: number;
  name: string;
  pos: Position | null;
  /** False when the player has no rating: the board shows "no rating", never a number. */
  rated: boolean;
}

/** Zone id to its places. A "spots" zone has fixed places (null is empty); a "tray" is a list without nulls. */
export type Placement = Readonly<Record<string, readonly (number | null)[]>>;

export interface Zone {
  id: string;
  kind: "spots" | "tray";
  label: string;
  /** The zone inside a sentence, with its article if it has one: "the bench", "Boston". */
  phrase: string;
  /** Number of places, for a "spots" zone. */
  places?: number;
}

export interface Place {
  zone: string;
  index: number;
}

export interface Move {
  playerId: number;
  from: Place;
  to: Place;
}

export type MoveResult = { ok: true; placement: Placement } | { ok: false; reason: string };

/**
 * A page's own refusal: returns the reason to show, or null to let the move through. `occupant` is
 * the player the move would change places with, or null when the place is empty or in a tray.
 */
export type MoveGuard = (move: Move, occupant: number | null) => string | null;
