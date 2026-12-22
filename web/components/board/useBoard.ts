import { useMemo, useState } from "react";

import { stepAdd, stepMove, stepReplace, stepUndo, startBoardChecked } from "./history";
import type { BoardState } from "./history";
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
}

const NO_PLAYERS: readonly BoardPlayer[] = [];

function playerNames(players: readonly BoardPlayer[]): Map<number, string> {
  return new Map(players.map((p) => [p.id, p.name] as const));
}

/**
 * The state of one board. Moves are checked by the pure rules in moves.ts and recorded in an undo
 * history. `players` gives the names the messages use.
 */
export function useBoard(
  zones: readonly Zone[],
  initial: Placement,
  players: readonly BoardPlayer[] = NO_PLAYERS,
): Board {
  const [state, setState] = useState<BoardState>(() => startBoardChecked(zones, initial, playerNames(players)));
  const names = useMemo(() => playerNames(players), [players]);

  return {
    placement: state.placement,
    move(move, guard) {
      const step = stepMove(zones, names, state, move, guard);
      setState(step.state);
      return step.ok;
    },
    add(playerId, to) {
      const step = stepAdd(zones, names, state, playerId, to);
      setState(step.state);
      return step.ok;
    },
    replace(placement, message) {
      const step = stepReplace(zones, state, placement, message, names);
      setState(step.state);
      return step.ok;
    },
    undo() {
      setState(stepUndo(state));
    },
    canUndo: state.past.length > 0,
    message: state.message,
  };
}
