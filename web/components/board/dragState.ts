/**
 * A press and a drag of one magnet, as a pure state machine. The component feeds pointer and
 * timer events in, acts on the outcome, and draws the state. No DOM here, so every rule is tested.
 */

export interface Point {
  readonly x: number;
  readonly y: number;
}

/**
 * A mouse drags after more travel than this. A finger that travels more before the hold is scrolling;
 * one that does not travel more after it has made a slow tap.
 */
export const DRAG_START_PX = 6;
/** A finger that holds this long without scrolling lifts the magnet. */
export const HOLD_MS = 200;

export type PointerKind = "mouse" | "touch" | "pen";

/** `grab` is the offset from the disc's centre to where the pointer went down. */
export type DragState =
  | { readonly kind: "idle" }
  | {
      readonly kind: "pressed";
      readonly pointerId: number;
      readonly playerId: number;
      readonly pointerType: PointerKind;
      readonly start: Point;
      /** Where the pointer is now: a held finger lifts the magnet here. */
      readonly last: Point;
      readonly grab: Point;
      readonly time: number;
    }
  | {
      readonly kind: "dragging";
      readonly pointerId: number;
      readonly playerId: number;
      readonly pointerType: PointerKind;
      readonly grab: Point;
      /** Where the pointer was at the lift. */
      readonly lift: Point;
      /** Where the disc's centre is now, in client pixels. */
      readonly centre: Point;
      /**
       * Whether the pointer has been further than DRAG_START_PX from the lift. A finger is never quite
       * still, so a release before that is a tap, not a drop.
       */
      readonly moved: boolean;
    };

export type DragEvent =
  | {
      readonly type: "down";
      readonly pointerId: number;
      readonly playerId: number;
      readonly pointerType: PointerKind;
      readonly point: Point;
      readonly discCentre: Point;
      readonly button: number;
      readonly isPrimary: boolean;
      readonly time: number;
    }
  | { readonly type: "move"; readonly pointerId: number; readonly point: Point; readonly buttons: number }
  | { readonly type: "up"; readonly pointerId: number; readonly point: Point }
  | { readonly type: "cancel"; readonly pointerId: number }
  | { readonly type: "holdElapsed"; readonly pointerId: number }
  | { readonly type: "escape" }
  | { readonly type: "playerGone"; readonly playerId: number };

/** What the component must do now. A drop is judged by the disc's centre, never the pointer. */
export type DragOutcome =
  | { readonly kind: "none" }
  | { readonly kind: "tap"; readonly playerId: number }
  | { readonly kind: "drop"; readonly playerId: number; readonly centre: Point }
  | { readonly kind: "cancel"; readonly playerId: number };

export interface DragStep {
  readonly state: DragState;
  readonly outcome: DragOutcome;
}

export const IDLE: DragState = { kind: "idle" };
const NONE: DragOutcome = { kind: "none" };

export function stepDrag(state: DragState, event: DragEvent): DragStep {
  switch (event.type) {
    case "down":
      return press(state, event);
    case "move":
      return move(state, event);
    case "up":
      return release(state, event.pointerId, event.point);
    case "cancel":
      return state.kind !== "idle" && state.pointerId === event.pointerId ? end(state) : stay(state);
    case "holdElapsed":
      return hold(state, event.pointerId);
    case "escape":
      return state.kind === "idle" ? stay(state) : end(state);
    case "playerGone":
      return state.kind !== "idle" && state.playerId === event.playerId ? end(state) : stay(state);
  }
}

function stay(state: DragState): DragStep {
  return { state, outcome: NONE };
}

function press(state: DragState, event: Extract<DragEvent, { type: "down" }>): DragStep {
  if (state.kind !== "idle" || !event.isPrimary || event.button !== 0) return stay(state);
  return {
    state: {
      kind: "pressed",
      pointerId: event.pointerId,
      playerId: event.playerId,
      pointerType: event.pointerType,
      start: event.point,
      last: event.point,
      grab: offset(event.point, event.discCentre),
      time: event.time,
    },
    outcome: NONE,
  };
}

function move(state: DragState, event: Extract<DragEvent, { type: "move" }>): DragStep {
  if (state.kind === "idle" || state.pointerId !== event.pointerId) return stay(state);
  const mouse = state.pointerType === "mouse";
  // A mouse that reports no button held has let go, wherever the event came from.
  if (mouse && event.buttons === 0) {
    return state.kind === "dragging"
      ? { state: IDLE, outcome: { kind: "drop", playerId: state.playerId, centre: at(state.grab, event.point) } }
      : { state: IDLE, outcome: NONE };
  }
  if (state.kind === "dragging") return { state: follow(state, event.point), outcome: NONE };
  if (distance(state.start, event.point) <= DRAG_START_PX) return stay({ ...state, last: event.point });
  // A finger that moves before the hold is scrolling the page, so the press is over.
  if (!mouse) return { state: IDLE, outcome: NONE };
  return { state: { ...lift(state, event.point), moved: true }, outcome: NONE };
}

function hold(state: DragState, pointerId: number): DragStep {
  if (state.kind !== "pressed" || state.pointerId !== pointerId || state.pointerType === "mouse") {
    return stay(state);
  }
  return { state: lift(state, state.last), outcome: NONE };
}

/** A release that has not travelled is a tap, whether the press was short or held: a slow tap picks the magnet up. */
function release(state: DragState, pointerId: number, point: Point): DragStep {
  if (state.kind === "idle" || state.pointerId !== pointerId) return stay(state);
  if (state.kind === "pressed" || !state.moved) return { state: IDLE, outcome: { kind: "tap", playerId: state.playerId } };
  return { state: IDLE, outcome: { kind: "drop", playerId: state.playerId, centre: at(state.grab, point) } };
}

/** Ends a press or a drag from outside: a drag gives the magnet back, a press does nothing. */
function end(state: DragState): DragStep {
  if (state.kind === "dragging") return { state: IDLE, outcome: { kind: "cancel", playerId: state.playerId } };
  return { state: IDLE, outcome: NONE };
}

/** The magnet leaves its place, with the pointer at `point`. */
function lift(state: Extract<DragState, { kind: "pressed" }>, point: Point): Extract<DragState, { kind: "dragging" }> {
  return {
    kind: "dragging",
    pointerId: state.pointerId,
    playerId: state.playerId,
    pointerType: state.pointerType,
    grab: state.grab,
    lift: point,
    centre: at(state.grab, point),
    moved: false,
  };
}

function follow(state: Extract<DragState, { kind: "dragging" }>, point: Point): DragState {
  return {
    ...state,
    centre: at(state.grab, point),
    moved: state.moved || distance(state.lift, point) > DRAG_START_PX,
  };
}

function offset(from: Point, to: Point): Point {
  return { x: from.x - to.x, y: from.y - to.y };
}

/** The disc's centre when the pointer is at `point` and the disc was grabbed at `grab`. */
function at(grab: Point, point: Point): Point {
  return { x: point.x - grab.x, y: point.y - grab.y };
}

function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}
