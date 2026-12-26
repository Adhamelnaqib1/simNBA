import { createContext, useContext } from "react";
import type { PointerEvent } from "react";

import type { DragState } from "./dragState";
import type { BoardPlayer, Place, Placement, Zone } from "./types";

export interface BoardContextValue {
  zones: readonly Zone[];
  placement: Placement;
  players: ReadonlyMap<number, BoardPlayer>;
  /** Tag text per player on this table, before any cutting. */
  tags: ReadonlyMap<number, string>;
  /** Whether this table has more than one court, so places name their court. */
  multi: boolean;
  /** What a press on a magnet does, said to a screen reader. */
  hint: string;
  /** The player picked up by tap or key, or null. */
  picked: number | null;
  /** The press and drag state machine. The magnets only draw it. */
  drag: DragState;
  /** The place the dragged disc would land on, or null. */
  over: Place | null;
  press(player: BoardPlayer, event: PointerEvent<HTMLButtonElement>): void;
  track(event: PointerEvent<HTMLButtonElement>): void;
  release(event: PointerEvent<HTMLButtonElement>): void;
  cancel(event: PointerEvent<HTMLButtonElement>): void;
  /** `clicks` is the click event's detail: 0 when a key or a screen reader made it, not a pointer. */
  activateMagnet(playerId: number, at: Place, clicks: number): void;
  activatePlace(at: Place): void;
}

export const BoardContext = createContext<BoardContextValue | null>(null);

export function useBoardContext(): BoardContextValue {
  const value = useContext(BoardContext);
  if (value === null) throw new Error("Board parts must be placed inside a MagnetTable.");
  return value;
}

/** The name of the picked player, which the places read to say what a press would do. */
export function pickedName(value: BoardContextValue): string | null {
  if (value.picked === null) return null;
  return value.players.get(value.picked)?.name ?? `Player ${value.picked}`;
}

/** A player id the page did not describe. Shown as unrated with no position, never as a number. */
export function unknownPlayer(id: number): BoardPlayer {
  return { id, name: `Player ${id}`, pos: null, rated: false };
}
