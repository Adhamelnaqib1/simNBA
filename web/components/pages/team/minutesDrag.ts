/**
 * One drag of a minutes slider, as pure steps. Every tick is worked out from the roster where the
 * drag began, so the ticks never add up, a drag there and back gives the start roster, and the
 * shown changes are measured from the start. The whole drag is one undo step.
 */
import { type RosterState, setMinutesStep } from "@/components/pages/team/rosterState";

/**
 * Where the current drag began, and the roster its last tick made. When the roster is not the one
 * the last tick made, something else changed it, so the drag starts again from the roster as it is.
 */
export interface DragState {
  readonly from: RosterState | null;
  readonly last: RosterState | null;
}

/** The first tick remembers the start; later ticks are worked out from it. */
export function dragTick(
  drag: DragState,
  now: RosterState,
  playerId: number,
  minutes: number,
  name: string,
): { readonly drag: DragState; readonly next: RosterState } {
  const fresh = drag.from === null || drag.last !== now;
  const from = fresh ? now : drag.from;
  const next = setMinutesStep(from, playerId, minutes, name);
  return { drag: { from, last: next }, next };
}

/**
 * The end of a drag. Returns the roster to undo back to when the minutes really changed, and
 * null when the drag went back to where it began or never moved.
 */
export function dragEnd(drag: DragState, now: RosterState): { readonly drag: DragState; readonly undoTo: RosterState | null } {
  const from = drag.from;
  const ended: DragState = { from: null, last: null };
  if (from === null || sameMinutes(from, now)) return { drag: ended, undoTo: null };
  return { drag: ended, undoTo: from };
}

function sameMinutes(a: RosterState, b: RosterState): boolean {
  return a.slots.every((slot) => b.slots.some((s) => s.playerId === slot.playerId && s.minutes === slot.minutes));
}
