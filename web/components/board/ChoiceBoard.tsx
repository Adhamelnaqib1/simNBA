"use client";

import type { ReactNode } from "react";
import { useMemo } from "react";

import styles from "./board.module.css";
import { BoardContext } from "./context";
import type { BoardContextValue } from "./context";
import { IDLE } from "./dragState";
import { tagLabels } from "./labels";
import { isMultiCourt } from "./spots";
import type { BoardPlayer, Place, Placement, Zone } from "./types";

interface Props {
  zones: readonly Zone[];
  placement: Placement;
  players: readonly BoardPlayer[];
  /** The accessible name of the board, such as "Who goes out". */
  label: string;
  /** What a press on a magnet does, said to screen readers, such as "Tap to take out.". */
  hint: string;
  /** A magnet was pressed. The page decides what that means. */
  onChoose(playerId: number): void;
  /** An empty place or the end of a tray was pressed. */
  onEmptyPress(place: Place): void;
  children?: ReactNode;
}

/**
 * A board where the page makes the choice: a press on a magnet or an empty place reports it, and
 * nothing is dragged or picked up. The magnets, places and trays look and read exactly as they do
 * on the team board, so a page can show its choice on the same court and bench.
 */
export function ChoiceBoard({ zones, placement, players, label, hint, onChoose, onEmptyPress, children }: Props) {
  const playersById = useMemo(() => new Map(players.map((p) => [p.id, p] as const)), [players]);
  const tags = useMemo(() => {
    const onTable = Object.values(placement)
      .flat()
      .filter((id): id is number => id !== null)
      .map((id) => ({ id, name: playersById.get(id)?.name ?? `Player ${id}` }));
    return tagLabels(onTable);
  }, [placement, playersById]);

  const context: BoardContextValue = {
    zones,
    placement,
    players: playersById,
    tags,
    multi: isMultiCourt(zones),
    hint,
    picked: null,
    drag: IDLE,
    over: null,
    // There is no drag here, so the pointer handlers have nothing to do.
    press: noop,
    track: noop,
    release: noop,
    cancel: noop,
    activateMagnet: (playerId) => onChoose(playerId),
    activatePlace: onEmptyPress,
  };

  return (
    <BoardContext.Provider value={context}>
      <div role="group" aria-label={label} className={styles.table}>
        {children}
      </div>
    </BoardContext.Provider>
  );
}

function noop(): void {
  return undefined;
}
