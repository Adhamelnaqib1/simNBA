import { describe, expect, it } from "vitest";

import { DRAG_START_PX, HOLD_MS, IDLE, stepDrag } from "@/components/board/dragState";
import type { DragEvent, DragState, DragStep, Point } from "@/components/board/dragState";

const DISC_CENTRE: Point = { x: 100, y: 200 };

function down(over: Partial<Extract<DragEvent, { type: "down" }>> = {}): DragEvent {
  return {
    type: "down",
    pointerId: 1,
    playerId: 7,
    pointerType: "mouse",
    point: { x: 110, y: 215 },
    discCentre: DISC_CENTRE,
    button: 0,
    isPrimary: true,
    time: 0,
    ...over,
  };
}

function run(state: DragState, events: DragEvent[]): DragStep {
  let step: DragStep = { state, outcome: { kind: "none" } };
  for (const event of events) step = stepDrag(step.state, event);
  return step;
}

function pressedMouse(): DragState {
  return run(IDLE, [down()]).state;
}

function pressedTouch(): DragState {
  return run(IDLE, [down({ pointerType: "touch" })]).state;
}

describe("a press", () => {
  it("starts when a primary button goes down on a magnet, holding the grab point", () => {
    const state = pressedMouse();
    expect(state).toMatchObject({ kind: "pressed", pointerId: 1, playerId: 7, pointerType: "mouse" });
    expect(state).toMatchObject({ grab: { x: 10, y: 15 } });
  });

  it("ignores a second pointer while a press is active", () => {
    const step = run(pressedMouse(), [down({ pointerId: 2 })]);
    expect(step.state).toEqual(pressedMouse());
  });

  it("ignores a press that is not the primary pointer", () => {
    expect(run(IDLE, [down({ isPrimary: false })]).state).toEqual(IDLE);
  });

  it("ignores any button but the main one", () => {
    expect(run(IDLE, [down({ button: 2 })]).state).toEqual(IDLE);
    expect(run(IDLE, [down({ button: 1 })]).state).toEqual(IDLE);
  });
});

describe("a mouse drag", () => {
  it("does not start until the pointer has moved more than 6px", () => {
    const at = (dx: number) => run(pressedMouse(), [{ type: "move", pointerId: 1, point: { x: 110 + dx, y: 215 }, buttons: 1 }]);
    expect(at(1).state.kind).toBe("pressed");
    expect(at(6).state.kind).toBe("pressed");
    expect(at(7).state.kind).toBe("dragging");
  });

  it("keeps the disc under the pointer by the same grab offset as it moves", () => {
    const step = run(pressedMouse(), [
      { type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 },
    ]);
    expect(step.state).toMatchObject({ kind: "dragging", centre: { x: 140, y: 245 } });
  });

  it("ends the press when no button is held any more, and drops where the disc is", () => {
    const step = run(pressedMouse(), [
      { type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 },
      { type: "move", pointerId: 1, point: { x: 160, y: 270 }, buttons: 0 },
    ]);
    expect(step.state).toEqual(IDLE);
    expect(step.outcome).toEqual({ kind: "drop", playerId: 7, centre: { x: 150, y: 255 } });
  });

  it("a release with no button before any drag is not a drop", () => {
    const step = run(pressedMouse(), [{ type: "move", pointerId: 1, point: { x: 111, y: 215 }, buttons: 0 }]);
    expect(step.state).toEqual(IDLE);
    expect(step.outcome.kind).toBe("none");
  });
});

describe("a touch press", () => {
  it("moving more than 6px before the hold is ordinary scrolling and ends the press", () => {
    const step = run(pressedTouch(), [{ type: "move", pointerId: 1, point: { x: 110, y: 190 }, buttons: 1 }]);
    expect(step.state).toEqual(IDLE);
    expect(step.outcome.kind).toBe("none");
  });

  it("moving 6px or less before the hold keeps the press", () => {
    const step = run(pressedTouch(), [{ type: "move", pointerId: 1, point: { x: 112, y: 215 }, buttons: 1 }]);
    expect(step.state.kind).toBe("pressed");
  });

  it("holding for 200ms lifts the magnet at the finger", () => {
    expect(HOLD_MS).toBe(200);
    const step = run(pressedTouch(), [{ type: "holdElapsed", pointerId: 1 }]);
    expect(step.state).toMatchObject({ kind: "dragging", centre: { x: 100, y: 200 } });
  });

  it("the hold does nothing to a mouse press", () => {
    const state = pressedMouse();
    expect(run(state, [{ type: "holdElapsed", pointerId: 1 }]).state).toEqual(state);
  });

  it("a lifted magnet follows the finger and drops where its disc is", () => {
    const step = run(pressedTouch(), [
      { type: "holdElapsed", pointerId: 1 },
      { type: "move", pointerId: 1, point: { x: 300, y: 400 }, buttons: 1 },
      { type: "up", pointerId: 1, point: { x: 300, y: 400 } },
    ]);
    expect(step.state).toEqual(IDLE);
    expect(step.outcome).toEqual({ kind: "drop", playerId: 7, centre: { x: 290, y: 385 } });
  });

  it("a slow tap, held past the hold time and released without any travel, is a tap", () => {
    const step = run(pressedTouch(), [{ type: "holdElapsed", pointerId: 1 }, { type: "up", pointerId: 1, point: { x: 110, y: 215 } }]);
    expect(step).toEqual({ state: IDLE, outcome: { kind: "tap", playerId: 7 } });
  });

  /** Holds a finger at `start`, lifts, moves by `dx` and lets go there. */
  function liftAndLetGo(dx: number, start = 110): DragStep {
    const point = { x: start + dx, y: 215 };
    return run(pressedTouch(), [
      { type: "move", pointerId: 1, point: { x: start, y: 215 }, buttons: 1 },
      { type: "holdElapsed", pointerId: 1 },
      { type: "move", pointerId: 1, point, buttons: 1 },
      { type: "up", pointerId: 1, point },
    ]);
  }

  it("a slow tap whose finger moves 2px, or as far as a drag needs, is still a tap", () => {
    expect(liftAndLetGo(2).outcome).toEqual({ kind: "tap", playerId: 7 });
    expect(liftAndLetGo(DRAG_START_PX).outcome).toEqual({ kind: "tap", playerId: 7 });
  });

  it("a lifted magnet that moves further than a drag needs is a drop", () => {
    expect(liftAndLetGo(DRAG_START_PX + 1).outcome.kind).toBe("drop");
  });

  it("the travel of a slow tap is measured from where the finger is at the lift, not from where it went down", () => {
    const step = run(pressedTouch(), [
      { type: "move", pointerId: 1, point: { x: 115, y: 215 }, buttons: 1 },
      { type: "holdElapsed", pointerId: 1 },
    ]);
    expect(step.state).toMatchObject({ kind: "dragging", centre: { x: 105, y: 200 } });
    expect(liftAndLetGo(4, 115).outcome).toEqual({ kind: "tap", playerId: 7 });
  });

  it("a lifted magnet that moves and is then released is a drop, even if it ends where it began", () => {
    const step = run(pressedTouch(), [
      { type: "holdElapsed", pointerId: 1 },
      { type: "move", pointerId: 1, point: { x: 130, y: 215 }, buttons: 1 },
      { type: "move", pointerId: 1, point: { x: 110, y: 215 }, buttons: 1 },
      { type: "up", pointerId: 1, point: { x: 110, y: 215 } },
    ]);
    expect(step.outcome).toEqual({ kind: "drop", playerId: 7, centre: { x: 100, y: 200 } });
  });
});

describe("releases and cancels", () => {
  it("a short press that is released is a tap", () => {
    const step = run(pressedMouse(), [{ type: "up", pointerId: 1, point: { x: 110, y: 215 } }]);
    expect(step).toEqual({ state: IDLE, outcome: { kind: "tap", playerId: 7 } });
  });

  it("a cancel during a drag gives the magnet back with no drop", () => {
    const step = run(pressedMouse(), [
      { type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 },
      { type: "cancel", pointerId: 1 },
    ]);
    expect(step).toEqual({ state: IDLE, outcome: { kind: "cancel", playerId: 7 } });
  });

  it("a cancel before the drag is nothing", () => {
    expect(run(pressedMouse(), [{ type: "cancel", pointerId: 1 }])).toEqual({ state: IDLE, outcome: { kind: "none" } });
  });

  it("a move from another pointer does not move the magnet being dragged", () => {
    const dragging = run(pressedMouse(), [{ type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 }]).state;
    expect(run(dragging, [{ type: "move", pointerId: 9, point: { x: 400, y: 400 }, buttons: 1 }]).state).toEqual(dragging);
  });

  it("events from another pointer change nothing", () => {
    const state = pressedMouse();
    expect(run(state, [{ type: "up", pointerId: 9, point: { x: 0, y: 0 } }]).state).toEqual(state);
    expect(run(state, [{ type: "cancel", pointerId: 9 }]).state).toEqual(state);
  });

  it("Escape cancels a drag, wherever the focus is", () => {
    const step = run(pressedMouse(), [
      { type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 },
      { type: "escape" },
    ]);
    expect(step).toEqual({ state: IDLE, outcome: { kind: "cancel", playerId: 7 } });
  });

  it("Escape with nothing pressed does nothing", () => {
    expect(run(IDLE, [{ type: "escape" }])).toEqual({ state: IDLE, outcome: { kind: "none" } });
  });

  it("when the player is gone, a press or a drag of that player ends and a drag is cancelled", () => {
    const dragging = run(pressedMouse(), [{ type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 }]).state;
    expect(run(dragging, [{ type: "playerGone", playerId: 7 }])).toEqual({
      state: IDLE,
      outcome: { kind: "cancel", playerId: 7 },
    });
    expect(run(pressedMouse(), [{ type: "playerGone", playerId: 7 }]).state).toEqual(IDLE);
  });

  it("a player who is gone does not end another player's drag", () => {
    const dragging = run(pressedMouse(), [{ type: "move", pointerId: 1, point: { x: 150, y: 260 }, buttons: 1 }]).state;
    expect(run(dragging, [{ type: "playerGone", playerId: 8 }]).state).toEqual(dragging);
  });
});
