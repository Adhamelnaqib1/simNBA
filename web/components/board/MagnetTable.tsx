"use client";

import type { CSSProperties, PointerEvent, ReactNode } from "react";
import { createPortal } from "react-dom";
import { useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react";

import styles from "./board.module.css";
import { BoardContext, unknownPlayer } from "./context";
import type { BoardContextValue } from "./context";
import { dropPlace, readTargets } from "./dropTarget";
import { HOLD_MS, IDLE, stepDrag } from "./dragState";
import type { DragEvent, DragState, Point, PointerKind } from "./dragState";
import { cx } from "./cx";
import { TAP_HINT, tagLabels } from "./labels";
import { MagnetFace, tagText } from "./MagnetFace";
import { isMultiCourt } from "./spots";
import type { Board } from "./useBoard";
import type { BoardPlayer, MoveGuard, Place, Zone } from "./types";

/** The press that is under way: where the disc was, how big it is, and where it came from. */
interface Press {
  playerId: number;
  diameter: number;
  origin: Place | null;
}

interface Props {
  zones: readonly Zone[];
  players: readonly BoardPlayer[];
  board: Board;
  /** Names the table for screen readers. */
  label: string;
  /** The page's own rule: returns a reason to refuse a move, or null to allow it. */
  canMove?: MoveGuard;
  /** Called when an empty place is pressed with nothing picked up. */
  onEmptyPress?: (place: Place) => void;
  children: ReactNode;
}

function sameplace(a: Place, b: Place): boolean {
  return a.zone === b.zone && a.index === b.index;
}

/**
 * Whether a player is still where they were. On a bench the index shifts when somebody before them
 * leaves, which is not their move, so on a bench only the zone counts. On a court the place counts.
 */
function stayedPut(zones: readonly Zone[], now: Place, before: Place): boolean {
  if (now.zone !== before.zone) return false;
  const zone = zones.find((z) => z.id === now.zone);
  return zone?.kind === "tray" || now.index === before.index;
}

/** Touch, pen and anything that is not a mouse are finger input: they scroll unless held. */
function pointerKind(type: string): PointerKind {
  if (type === "mouse") return "mouse";
  return type === "pen" ? "pen" : "touch";
}

function centreOf(element: HTMLElement): Point | null {
  const disc = element.querySelector<HTMLElement>("[data-disc]");
  if (disc === null) return null;
  const rect = disc.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

/**
 * The sizes a magnet has where it sits, as the variables its face is drawn from. A court's sizes
 * follow the court's width, which the drag layer on the page does not know, so they are read once.
 */
function sizesOf(magnet: HTMLElement, diameter: number): CSSProperties {
  const tag = magnet.querySelector<HTMLElement>("[data-tag]");
  if (tag === null) throw new Error("A magnet has no name tag.");
  const drawn = getComputedStyle(tag);
  return {
    "--d": `${diameter}px`,
    "--tag-font": drawn.fontSize,
    "--tag-line": drawn.lineHeight,
    "--tag-pad-x": drawn.getPropertyValue("--tag-pad-x"),
    "--tag-pad-y": drawn.getPropertyValue("--tag-pad-y"),
    "--tag-gap": drawn.getPropertyValue("--tag-gap"),
  } as CSSProperties;
}

/**
 * Holds a set of zones that one board shares: the magnets, the picked magnet, the drag, focus and
 * the live region. The three ways to move (drag, tap, keyboard) all end in `submit`. A press and
 * drag is one state machine (dragState.ts); this component feeds it events and acts on the outcome.
 */
export function MagnetTable({ zones, players, board, label, canMove, onEmptyPress, children }: Props) {
  const playersById = useMemo(() => new Map(players.map((p) => [p.id, p] as const)), [players]);
  const tags = useMemo(() => {
    const onTable = Object.values(board.placement)
      .flat()
      .filter((id): id is number => id !== null)
      .map((id) => ({ id, name: playersById.get(id)?.name ?? `Player ${id}` }));
    return tagLabels(onTable);
  }, [board.placement, playersById]);
  const multi = isMultiCourt(zones);

  const [picked, setPicked] = useState<number | null>(null);
  const pickedFrom = useRef<Place | null>(null);
  // The newest machine state, updated at once by every event, so two events in one task both count.
  const machine = useRef<DragState>(IDLE);
  const [drag, setDrag] = useState<DragState>(IDLE);
  const [over, setOver] = useState<Place | null>(null);
  // The sizes of the magnet being dragged, kept in state so the drag layer draws it the same size.
  const [liftedSizes, setLiftedSizes] = useState<CSSProperties>({});
  const press = useRef<Press | null>(null);
  const root = useRef<HTMLDivElement>(null);
  // A drag ends with a click on the same magnet in some browsers; that click is not a tap.
  const justDragged = useRef(false);
  const focusNext = useRef<number | null>(null);

  // Focus follows the moved magnet: after a move it is a new element, so it is found after render.
  useEffect(() => {
    const id = focusNext.current;
    if (id === null) return;
    focusNext.current = null;
    root.current?.querySelector<HTMLElement>(`[data-player="${id}"]`)?.focus({ preventScroll: true });
  });

  function locate(playerId: number): Place | null {
    for (const zone of zones) {
      const index = board.placement[zone.id]?.indexOf(playerId) ?? -1;
      if (index >= 0) return { zone: zone.id, index };
    }
    return null;
  }

  /**
   * Moves the player to `to`. Whatever the outcome, focus goes back to that player. The pick ends only when
   * the picked player is the one moved: somebody else's move leaves the pick as it is.
   */
  function submit(playerId: number, to: Place): boolean {
    const from = locate(playerId);
    if (playerId === picked) setPicked(null);
    focusNext.current = playerId;
    if (from === null) return false;
    return board.move({ playerId, from, to }, canMove);
  }

  /** The place a disc centred at `centre` would land on, read from this table only. */
  function targetAt(centre: Point): Place | null {
    const current = press.current;
    if (current === null || root.current === null) return null;
    const { spots, trays } = readTargets(root.current);
    const target = dropPlace(centre, current.diameter, spots, trays);
    if (target === null || current.origin === null || sameplace(target, current.origin)) return null;
    return target;
  }

  function refreshOver(): void {
    const state = machine.current;
    if (state.kind === "dragging") setOver(targetAt(state.centre));
  }

  function dispatch(event: DragEvent): void {
    const step = stepDrag(machine.current, event);
    machine.current = step.state;
    setDrag(step.state);
    if (step.state.kind === "dragging") refreshOver();
    if (step.outcome.kind === "drop") {
      // A drop judged by the disc's centre. A drop with no place, or on its own place, changes nothing.
      const target = targetAt(step.outcome.centre);
      justDragged.current = true;
      setTimeout(() => {
        justDragged.current = false;
      }, 0);
      if (target !== null) submit(step.outcome.playerId, target);
    }
    // A drag that Escape ends is still a drag: the click that may follow its release is not a tap.
    // Unlike a drop, this is not cleared by a timer; the next press clears it, so a late click is ignored.
    if (step.outcome.kind === "cancel") justDragged.current = true;
    if (step.state.kind === "idle") {
      press.current = null;
      setOver(null);
    }
  }

  function onPressStart(player: BoardPlayer, event: PointerEvent<HTMLButtonElement>): void {
    const centre = centreOf(event.currentTarget);
    const disc = event.currentTarget.querySelector<HTMLElement>("[data-disc]");
    if (centre === null || disc === null) return;
    const before = machine.current;
    dispatch({
      type: "down",
      pointerId: event.pointerId,
      playerId: player.id,
      pointerType: pointerKind(event.pointerType),
      point: { x: event.clientX, y: event.clientY },
      discCentre: centre,
      button: event.button,
      isPrimary: event.isPrimary,
      time: event.timeStamp,
    });
    if (before.kind !== "idle" || machine.current.kind !== "pressed") return;
    press.current = { playerId: player.id, diameter: disc.getBoundingClientRect().width, origin: locate(player.id) };
    setLiftedSizes(sizesOf(event.currentTarget, press.current.diameter));
    justDragged.current = false;
    // The pointer stays with this magnet to the end of the press, even off the magnet or the window.
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function onPressMove(event: PointerEvent<HTMLButtonElement>): void {
    if (machine.current.kind === "idle") return;
    dispatch({
      type: "move",
      pointerId: event.pointerId,
      point: { x: event.clientX, y: event.clientY },
      buttons: event.buttons,
    });
  }

  function onPressEnd(event: PointerEvent<HTMLButtonElement>): void {
    dispatch({ type: "up", pointerId: event.pointerId, point: { x: event.clientX, y: event.clientY } });
  }

  function onPressCancel(event: PointerEvent<HTMLButtonElement>): void {
    dispatch({ type: "cancel", pointerId: event.pointerId });
  }

  function activateMagnet(playerId: number, at: Place, clicks: number): void {
    // Only a pointer's click can be the tail of a drag. A key press always counts.
    const endsDrag = justDragged.current && clicks > 0;
    justDragged.current = false;
    if (endsDrag) return;
    if (picked === null) {
      pickedFrom.current = at;
      setPicked(playerId);
    } else if (picked === playerId) {
      setPicked(null);
    } else {
      submit(picked, at);
    }
  }

  function activatePlace(at: Place): void {
    if (picked === null) {
      onEmptyPress?.(at);
      return;
    }
    submit(picked, at);
  }

  // A pick or a drag ends when its own player is moved or gone: replace() can do that under either. When
  // only the others on the bench changed, it goes on from where that player is now.
  const endIfMoved = useEffectEvent(() => {
    if (picked !== null && pickedFrom.current !== null) {
      const now = locate(picked);
      if (now === null || !stayedPut(zones, now, pickedFrom.current)) {
        setPicked(null);
      } else {
        pickedFrom.current = now;
      }
    }
    const state = machine.current;
    if (state.kind !== "idle") {
      const held = press.current;
      const now = locate(state.playerId);
      if (held === null || held.origin === null || now === null || !stayedPut(zones, now, held.origin)) {
        dispatch({ type: "playerGone", playerId: state.playerId });
      } else {
        press.current = { ...held, origin: now };
        // A magnet whose element moved in the list has lost the pointer, so it takes it again.
        const element = root.current?.querySelector(`[data-player="${state.playerId}"]`);
        if (element?.hasPointerCapture(state.pointerId) === false) element.setPointerCapture(state.pointerId);
        refreshOver();
      }
    }
  });
  // A layout effect, so a moved magnet takes the pointer again in the same step as its move: after a
  // paint the browser has already said that the pointer is lost, and that ends the drag.
  useLayoutEffect(() => {
    endIfMoved();
  }, [board.placement]);

  // A finger that holds still for the hold time lifts its magnet.
  const onHold = useEffectEvent((pointerId: number) => dispatch({ type: "holdElapsed", pointerId }));
  const holding = drag.kind === "pressed" && drag.pointerType !== "mouse" ? drag.pointerId : null;
  useEffect(() => {
    if (holding === null) return;
    const timer = setTimeout(() => onHold(holding), HOLD_MS);
    return () => clearTimeout(timer);
  }, [holding]);

  // Escape cancels a drag wherever the focus is.
  const onEscape = useEffectEvent(() => dispatch({ type: "escape" }));
  const active = drag.kind !== "idle";
  useEffect(() => {
    if (!active) return;
    const onKey = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape") onEscape();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [active]);

  // A finger may scroll the page until its hold lifts the magnet; from then on its moves do not. The
  // listener is added on mount: the browser decides at touchstart whether a touch may scroll, so a
  // listener added during the press would come too late to hold the page still.
  useEffect(() => {
    const table = root.current;
    if (table === null) return;
    const hold = (event: TouchEvent): void => {
      if (machine.current.kind === "dragging") event.preventDefault();
    };
    table.addEventListener("touchmove", hold, { passive: false });
    return () => table.removeEventListener("touchmove", hold);
  }, []);

  // The page may scroll under a drag: the place under the disc is measured again.
  const onScroll = useEffectEvent(() => refreshOver());
  const dragging = drag.kind === "dragging";
  useEffect(() => {
    if (!dragging) return;
    const scrolled = (): void => onScroll();
    window.addEventListener("scroll", scrolled, { capture: true, passive: true });
    return () => window.removeEventListener("scroll", scrolled, { capture: true });
  }, [dragging]);

  // Escape puts a picked magnet back wherever the focus is. Focus comes back to the magnet only when
  // it was already on this board.
  const endPick = useEffectEvent(() => {
    if (picked === null) return;
    if (root.current?.contains(document.activeElement) ?? false) focusNext.current = picked;
    setPicked(null);
  });
  const hasPick = picked !== null;
  useEffect(() => {
    if (!hasPick) return;
    const onKey = (event: globalThis.KeyboardEvent): void => {
      if (event.key === "Escape") endPick();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [hasPick]);

  const context: BoardContextValue = {
    zones,
    placement: board.placement,
    players: playersById,
    tags,
    multi,
    hint: TAP_HINT,
    picked,
    drag,
    over,
    press: onPressStart,
    track: onPressMove,
    release: onPressEnd,
    cancel: onPressCancel,
    activateMagnet,
    activatePlace,
  };

  return (
    <BoardContext.Provider value={context}>
      <div
        role="group"
        aria-label={label}
        className={cx(styles.table, dragging && styles.selectNone)}
        ref={root}
        onContextMenu={(event) => {
          // A long press on a phone, or a right click mid-press, must not open the menu over a drag.
          if (machine.current.kind !== "idle") event.preventDefault();
        }}
      >
        {children}
        <p role="status" className={styles.announce}>
          {/* The key changes with every message, so the same text said again is announced again. */}
          <span key={board.serial} data-serial={board.serial}>
            {board.message}
          </span>
        </p>
      </div>
      {dragLayer(drag, liftedSizes, playersById, tags)}
    </BoardContext.Provider>
  );
}

/**
 * The magnet in the air: drawn once, in a layer on the page, above the court and the tray. It is
 * moved by transform only, with no transition, so it stays under the pointer.
 */
function dragLayer(
  drag: DragState,
  sizes: CSSProperties,
  players: ReadonlyMap<number, BoardPlayer>,
  tags: ReadonlyMap<number, string>,
): ReactNode {
  if (drag.kind !== "dragging" || typeof document === "undefined") return null;
  const player = players.get(drag.playerId) ?? unknownPlayer(drag.playerId);
  const style: CSSProperties = {
    ...sizes,
    transform: `translate3d(${drag.centre.x}px, ${drag.centre.y}px, 0) translate(-50%, -50%)`,
  };
  return createPortal(
    <div className={styles.dragFace} data-drag-layer="" aria-hidden="true" style={style}>
      <MagnetFace player={player} tag={tagText(player, tags, { tray: false })} />
    </div>,
    document.body,
  );
}
