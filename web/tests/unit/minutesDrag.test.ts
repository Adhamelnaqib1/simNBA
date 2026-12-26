import { describe, expect, it } from "vitest";

import { dragEnd, dragTick, type DragState } from "@/components/pages/team/minutesDrag";
import { type RosterState, removeStep, startingPlacement } from "@/components/pages/team/rosterState";
import type { Position, Slot } from "@/lib/data/types";

const SLOTS: Slot[] = [
  { playerId: 1, minutes: 40 },
  { playerId: 2, minutes: 36 },
  { playerId: 3, minutes: 34 },
  { playerId: 4, minutes: 32 },
  { playerId: 5, minutes: 30 },
  { playerId: 6, minutes: 26 },
  { playerId: 7, minutes: 22 },
  { playerId: 8, minutes: 20 },
];
const posOf = (id: number): Position | null => (id === 4 ? "C" : "G");
const NO_DRAG: DragState = { from: null, last: null };

function roster(): RosterState {
  return {
    team: 1,
    season: "2025-26",
    slots: SLOTS,
    placement: startingPlacement(SLOTS, posOf, []),
    note: { message: "", deltas: {} },
  };
}

const minutesOf = (state: RosterState, id: number): number =>
  state.slots.find((s) => s.playerId === id)?.minutes ?? -1;

/** Runs a drag of `ticks` moves, each one computed as the reader's slider would report it. */
function drag(start: RosterState, playerId: number, ticks: readonly number[]): { now: RosterState; drag: DragState } {
  let now = start;
  let state: DragState = NO_DRAG;
  for (const minutes of ticks) {
    const step = dragTick(state, now, playerId, minutes, "Player");
    state = step.drag;
    now = step.next;
  }
  return { now, drag: state };
}

describe("a minutes drag", () => {
  it("gives the same roster however many ticks it takes to reach the same value", () => {
    const one = drag(roster(), 1, [46]).now;
    const many = drag(roster(), 1, Array.from({ length: 60 }, (_, i) => 40 + ((i + 1) * 6) / 60)).now;
    expect(many.slots).toEqual(one.slots);
  });

  it("gives the start roster back when the drag goes there and back", () => {
    const start = roster();
    const back = drag(start, 1, [44, 46, 42, 40]);
    expect(back.now.slots).toEqual(start.slots);
    expect(dragEnd(back.drag, back.now).undoTo).toBeNull();
  });

  it("measures the shown change from where the drag began, not from the last tick", () => {
    const { now } = drag(roster(), 1, [41, 43, 46]);
    expect(now.note.deltas[1]).toBeCloseTo(6, 6);
    expect(Object.values(now.note.deltas).reduce((sum, d) => sum + d, 0)).toBeCloseTo(0, 6);
  });

  it("is one undo step, the roster before the drag began", () => {
    const start = roster();
    const ended = dragEnd(drag(start, 1, [41, 43, 46]).drag, drag(start, 1, [41, 43, 46]).now);
    expect(ended.undoTo).toEqual(start);
    expect(ended.drag).toEqual(NO_DRAG);
  });

  it("keeps the team at 240 minutes and the player at the value reached", () => {
    const { now } = drag(roster(), 1, [30, 35, 47.9]);
    expect(now.slots.reduce((sum, s) => sum + s.minutes, 0)).toBeCloseTo(240, 6);
    expect(minutesOf(now, 1)).toBeCloseTo(47.9, 6);
  });

  it("starts again from the roster as it is when a change was made without the drag", () => {
    const first = dragTick(NO_DRAG, roster(), 1, 46, "Player");
    const removed = removeStep(first.next, 4, "Player 4");
    const later = dragTick(first.drag, removed, 1, 44, "Player");
    expect(later.next.slots.some((s) => s.playerId === 4)).toBe(false);
    expect(later.next.slots.reduce((sum, s) => sum + s.minutes, 0)).toBeCloseTo(240, 6);
  });
});
