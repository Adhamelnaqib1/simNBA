"use client";

import type { KeyboardEvent, PointerEvent, ReactNode } from "react";
import { useEffect, useMemo, useRef, useState } from "react";

import { BoardContext } from "./context";
import type { BoardContextValue, DragState } from "./context";
import styles from "./board.module.css";
import { tagLabels } from "./labels";
import type { Board } from "./useBoard";
import type { BoardPlayer, MoveGuard, Place, Zone } from "./types";

/** How far a press must travel before it counts as a drag. */
const DRAG_START_PX = 6;
/** How long a magnet takes to slide back when a drop does not land. */
const SETTLE_MS = 140;

interface Props {
  zones: readonly Zone[];
  players: readonly BoardPlayer[];
  board: Board;
  /** Names the table for screen readers. */
  label: string;
  /** The page's own rule: returns a reason to refuse a move, or null to allow it. */
  canMove?: MoveGuard;
  children: ReactNode;
}

function sameplace(a: Place, b: Place): boolean {
  return a.zone === b.zone && a.index === b.index;
}

/** The place under a point. Magnets and places carry data-zone and data-index on their wrapper. */
function placeAt(x: number, y: number): Place | null {
  const element = document.elementFromPoint(x, y)?.closest<HTMLElement>("[data-zone]");
  const zone = element?.dataset.zone;
  const index = Number(element?.dataset.index);
  if (zone === undefined || !Number.isInteger(index)) return null;
  return { zone, index };
}

/**
 * Holds a set of zones that one board shares: the magnets, the picked magnet, the drag, focus and
 * the live region. The three ways to move (drag, tap, keyboard) all end in `submit`.
 */
export function MagnetTable({ zones, players, board, label, canMove, children }: Props) {
  const playersById = useMemo(() => new Map(players.map((p) => [p.id, p] as const)), [players]);
  const tags = useMemo(() => {
    const onTable = Object.values(board.placement)
      .flat()
      .filter((id): id is number => id !== null)
      .map((id) => ({ id, name: playersById.get(id)?.name ?? `Player ${id}` }));
    return tagLabels(onTable);
  }, [board.placement, playersById]);

  const [picked, setPicked] = useState<number | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const press = useRef<{ id: number; x: number; y: number; pointerId: number; dragging: boolean } | null>(
    null,
  );
  // A drag ends with a click on the same magnet in some browsers; that click is not a tap.
  const justDragged = useRef(false);
  const focusNext = useRef<number | null>(null);
  const settleTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Focus follows the moved magnet: after a move it is a new element, so it is found after render.
  useEffect(() => {
    const id = focusNext.current;
    if (id === null) return;
    focusNext.current = null;
    root.current?.querySelector<HTMLElement>(`[data-player="${id}"]`)?.focus({ preventScroll: true });
  });

  useEffect(() => () => clearTimeout(settleTimer.current ?? undefined), []);

  function locate(playerId: number): Place | null {
    for (const zone of zones) {
      const index = board.placement[zone.id]?.indexOf(playerId) ?? -1;
      if (index >= 0) return { zone: zone.id, index };
    }
    return null;
  }

  /** Moves the player to `to`. Whatever the outcome, the pick ends and focus goes back to him. */
  function submit(playerId: number, to: Place): boolean {
    const from = locate(playerId);
    setPicked(null);
    focusNext.current = playerId;
    if (from === null) return false;
    return board.move({ playerId, from, to }, canMove);
  }

  function settle(): void {
    setDrag((current) => (current === null ? null : { ...current, dx: 0, dy: 0, over: null, settling: true }));
    clearTimeout(settleTimer.current ?? undefined);
    settleTimer.current = setTimeout(() => setDrag(null), SETTLE_MS);
  }

  function activateMagnet(playerId: number, at: Place): void {
    if (justDragged.current) return;
    if (picked === null) {
      setPicked(playerId);
    } else if (picked === playerId) {
      setPicked(null);
    } else {
      submit(picked, at);
    }
  }

  function activatePlace(at: Place): void {
    if (picked === null) return;
    submit(picked, at);
  }

  function onPressStart(playerId: number, event: PointerEvent<HTMLButtonElement>): void {
    if (event.button !== 0) return;
    justDragged.current = false;
    press.current = { id: playerId, x: event.clientX, y: event.clientY, pointerId: event.pointerId, dragging: false };
  }

  function onPressMove(event: PointerEvent<HTMLButtonElement>): void {
    const current = press.current;
    if (current === null || current.pointerId !== event.pointerId) return;
    const dx = event.clientX - current.x;
    const dy = event.clientY - current.y;
    if (!current.dragging) {
      if (Math.hypot(dx, dy) < DRAG_START_PX) return;
      current.dragging = true;
      justDragged.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
    }
    const origin = locate(current.id);
    const over = placeAt(event.clientX, event.clientY);
    setDrag({
      playerId: current.id,
      dx,
      dy,
      over: over !== null && origin !== null && !sameplace(over, origin) ? over : null,
      settling: false,
    });
  }

  function onPressEnd(event: PointerEvent<HTMLButtonElement>): void {
    const current = press.current;
    press.current = null;
    if (current === null || current.pointerId !== event.pointerId || !current.dragging) return;
    // The click that may follow this release comes in the same task; clear the flag after it.
    setTimeout(() => {
      justDragged.current = false;
    }, 0);
    const origin = locate(current.id);
    const over = placeAt(event.clientX, event.clientY);
    if (over !== null && origin !== null && !sameplace(over, origin) && submit(current.id, over)) {
      setDrag(null);
      return;
    }
    settle();
  }

  function onPressCancel(event: PointerEvent<HTMLButtonElement>): void {
    const current = press.current;
    press.current = null;
    if (current === null || current.pointerId !== event.pointerId || !current.dragging) return;
    setTimeout(() => {
      justDragged.current = false;
    }, 0);
    settle();
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>): void {
    if (event.key !== "Escape" || picked === null) return;
    focusNext.current = picked;
    setPicked(null);
  }

  const context: BoardContextValue = {
    zones,
    placement: board.placement,
    players: playersById,
    tags,
    picked,
    drag,
    press: onPressStart,
    track: onPressMove,
    release: onPressEnd,
    cancel: onPressCancel,
    activateMagnet,
    activatePlace,
  };

  return (
    <BoardContext.Provider value={context}>
      <div role="group" aria-label={label} className={styles.table} ref={root} onKeyDown={onKeyDown}>
        {children}
        <p role="status" className={styles.announce}>
          {board.message}
        </p>
      </div>
    </BoardContext.Provider>
  );
}
