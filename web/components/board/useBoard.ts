import { useMemo, useRef, useState } from "react";

import { stepAdd, stepMove, stepReplace, stepUndo, startBoardChecked } from "./history";
import type { BoardState, Names, Step } from "./history";
import type { BoardPlayer, Move, MoveGuard, Placement, Place, Zone } from "./types";

export interface Board {
  placement: Placement;
  /** Makes a move. Returns false when it was refused; the reason is in `message`. */
  move(move: Move, guard?: MoveGuard): boolean;
  /** Adds a player who is not on the board yet. Returns false when refused. */
  add(playerId: number, to: Place): boolean;
  /** Sets a whole placement as one undo step. Refused, with a reason, when the placement is bad. */
  replace(placement: Placement, message?: string): boolean;
  undo(): void;
  canUndo: boolean;
  /** The last move, refusal or undo, in plain words. */
  message: string;
  /** Counts every message, so the same message said twice is announced twice. */
  serial: number;
}

const NO_PLAYERS: readonly BoardPlayer[] = [];

function playerNames(players: readonly BoardPlayer[]): Map<number, string> {
  return new Map(players.map((p) => [p.id, p.name] as const));
}

/**
 * The state of one board. Moves are checked by the pure rules in moves.ts and recorded in an undo
 * history. `players` gives the names the messages use. Every call works from the newest state, so
 * two calls in one handler both count, and each returns its own result.
 */
export function useBoard(
  zones: readonly Zone[],
  initial: Placement,
  players: readonly BoardPlayer[] = NO_PLAYERS,
): Board {
  const [state, setState] = useState<BoardState>(() => startBoardChecked(zones, initial, playerNames(players)));
  const latest = useRef<BoardState>(state);
  const names: Names = useMemo(() => playerNames(players), [players]);

  function run(step: (current: BoardState) => Step): boolean {
    const next = step(latest.current);
    latest.current = next.state;
    setState(next.state);
    return next.ok;
  }

  return {
    placement: state.placement,
    move(move, guard) {
      return run((current) => stepMove(zones, names, current, move, guard));
    },
    add(playerId, to) {
      return run((current) => stepAdd(zones, names, current, playerId, to));
    },
    replace(placement, message) {
      return run((current) => stepReplace(zones, current, placement, message, names));
    },
    undo() {
      run((current) => ({ state: stepUndo(current), ok: true }));
    },
    canUndo: state.past.length > 0,
    message: state.message,
    serial: state.serial,
  };
}
