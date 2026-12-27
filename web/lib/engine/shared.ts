/**
 * Helpers both engine halves need: the abort rules every question follows, and the rating table
 * the model functions read.
 */
import type { Draws } from "@/lib/data/load";
import type { Player, Slot, Tier } from "@/lib/data/types";
import { abortError } from "@/lib/results/abort";
import type { Outcome } from "@/lib/results/types";
import type { RatingTable } from "@/lib/model/project";

/** Refuses to go on once the question has been dropped: no calculation after an abort. */
export function checkNotAborted(signal: AbortSignal): void {
  if (signal.aborted) throw abortError();
}

/**
 * Waits for `work`, or rejects with an AbortError as soon as the signal aborts. The work itself is
 * not cancelled: a file it loads is shared with other questions, which must not be disturbed. The
 * abort listener is removed once the question has settled.
 */
export function untilAborted<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const settle = (action: () => void): void => {
      signal.removeEventListener("abort", onAbort);
      action();
    };
    const onAbort = (): void => settle(() => reject(abortError()));
    if (signal.aborted) onAbort();
    else signal.addEventListener("abort", onAbort, { once: true });
    work.then(
      (value) => settle(() => resolve(value)),
      (cause: unknown) => settle(() => reject(cause)),
    );
  });
}

/** The answer to a question that still needs a choice. */
export function incomplete<T>(): Outcome<T> {
  return { ok: false, problem: { kind: "incomplete" } };
}

/** The rating table the model reads: every known player, and the draws of the rated ones. */
export function ratingTableOf(players: readonly Player[], draws: Draws): RatingTable {
  return { players: new Map(players.map((player) => [player.id, player])), draws };
}

/**
 * The data tiers a projection of a team in `season` names. Only the newest season (teams.json's)
 * has its minutes from box scores, so box is added for it; a tier the list already names is not
 * named twice. A null season is a team with no season set, which is not the newest.
 */
export function projectionTiers(base: readonly Tier[], season: string | null, newest: string): Tier[] {
  if (season !== newest || base.includes("box")) return [...base];
  return [...base, "box"];
}

/**
 * Players with minutes in either roster, once each: the before roster's players in its order, then
 * the players who join, so the incoming player comes last.
 */
export function unratedCandidates(before: readonly Slot[], after: readonly Slot[]): number[] {
  const minutesBefore = new Map(before.map((slot) => [slot.playerId, slot.minutes]));
  const minutesAfter = new Map(after.map((slot) => [slot.playerId, slot.minutes]));
  const joining = after.map((slot) => slot.playerId).filter((id) => !minutesBefore.has(id));
  const ids = [...before.map((slot) => slot.playerId), ...joining];
  return ids.filter((id) => (minutesBefore.get(id) ?? 0) > 0 || (minutesAfter.get(id) ?? 0) > 0);
}
