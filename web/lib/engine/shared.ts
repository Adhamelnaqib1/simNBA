/**
 * Helpers both engine halves need: the abort rules every question follows, and the rating table
 * the model functions read.
 */
import type { Draws } from "@/lib/data/load";
import type { Player } from "@/lib/data/types";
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
