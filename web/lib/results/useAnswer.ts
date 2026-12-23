import { useCallback, useEffect, useRef, useState } from "react";

import type { Outcome, Problem } from "@/lib/results/types";

/** Asks the engine one question. The signal aborts when the question is dropped. */
export type Question<T> = (signal: AbortSignal) => Promise<Outcome<T>>;

/**
 * The last good answer and the key it answered. A page may show it only marked as old, and only
 * when its key is about the same team or player as the key the page shows now. The page builds
 * the keys, so it can check that; a different subject is never shown as the previous answer.
 */
export interface Previous<T> {
  key: string;
  value: T;
}

/** What the page shows. */
export type AnswerState<T> =
  | { status: "idle" }
  | { status: "working"; previous: Previous<T> | null }
  | { status: "problem"; problem: Problem }
  | { status: "failed"; cause: unknown; retry: () => void }
  | { status: "ready"; value: T };

/** How one question ended. Any rejection is a failure unless the question was dropped by its cancel. */
export type Result<T> = { kind: "answer"; outcome: Outcome<T> } | { kind: "error"; cause: unknown };

/** The outcome of one attempt at one key. */
export interface Settled<T> {
  key: string;
  attempt: number;
  result: Result<T>;
}

/** The last settled attempt, and the last good answer. */
export interface AnswerRecord<T> {
  settled: Settled<T> | null;
  good: Previous<T> | null;
}

/** The question the page wants now. `enabled` is false when there is nothing to ask. */
export interface Run {
  key: string;
  attempt: number;
  enabled: boolean;
}

/**
 * Starts `ask` for one key and attempt and reports how it ended through `report`. Returns the
 * cancel function: it aborts the question's signal, and after it runs nothing is reported, so an
 * answer that arrives late (after the key changed or the page unmounted) never reaches the page.
 * The only abort that drops an outcome is this cancel; an AbortError that this question's own
 * signal did not cause is a failure, so the page never waits on it for ever.
 */
export function runQuestion<T>(
  ask: Question<T>,
  key: string,
  attempt: number,
  report: (settled: Settled<T>) => void,
): () => void {
  const controller = new AbortController();
  // The Promise constructor turns a throw from `ask` itself into a rejection.
  new Promise<Outcome<T>>((resolve) => resolve(ask(controller.signal))).then(
    (outcome) => {
      if (!controller.signal.aborted) {
        report({ key, attempt, result: { kind: "answer", outcome } });
      }
    },
    (cause: unknown) => {
      if (!controller.signal.aborted) {
        report({ key, attempt, result: { kind: "error", cause } });
      }
    },
  );
  return () => controller.abort();
}

/** Stores a settled attempt; a ready answer also becomes the last good one, with its key. */
export function recordSettled<T>(record: AnswerRecord<T>, settled: Settled<T>): AnswerRecord<T> {
  const { result } = settled;
  if (result.kind === "answer" && result.outcome.ok) {
    return { settled, good: { key: settled.key, value: result.outcome.value } };
  }
  return { settled, good: record.good };
}

/**
 * Forgets what a run settled when the run changes: a new key, a retry, or going idle. The old
 * settled result is dropped, so an earlier key that comes back shows working and never its old
 * answer or failure. Going idle also drops the previous answer.
 */
export function startRecord<T>(record: AnswerRecord<T>, from: Run, to: Run): AnswerRecord<T> {
  if (from.key === to.key && from.attempt === to.attempt && from.enabled === to.enabled) {
    return record;
  }
  return { settled: null, good: to.enabled ? record.good : null };
}

/**
 * The state to show for the request. A settled attempt counts only when its key and attempt both
 * match; until then the page is working and keeps the last good answer.
 */
export function answerFor<T>(
  record: AnswerRecord<T>,
  request: Run,
  retry: () => void,
): AnswerState<T> {
  if (!request.enabled) return { status: "idle" };
  const { settled } = record;
  if (settled === null || settled.key !== request.key || settled.attempt !== request.attempt) {
    return { status: "working", previous: record.good };
  }
  const { result } = settled;
  if (result.kind === "error") return { status: "failed", cause: result.cause, retry };
  if (!result.outcome.ok) return { status: "problem", problem: result.outcome.problem };
  return { status: "ready", value: result.outcome.value };
}

/**
 * Asks the engine `ask` for `key` and reports idle, working, problem, failed or ready.
 *
 * - A new key, or a retry, aborts the running question and starts a new one.
 * - A new `ask` under the same key is not asked again: the question runs with the `ask` the page
 *   passed when the key or attempt last changed, and `ask` changes alone never restart it.
 * - `null` means there is nothing to ask: the page is idle and the previous answer is dropped.
 * - Unmounting aborts the running question.
 *
 * The state logic lives in `runQuestion`, `recordSettled`, `startRecord` and `answerFor`, which
 * the tests call directly. The page's own wiring is tested end to end on /parts/answers/.
 */
export function useAnswer<T>(ask: Question<T> | null, key: string): AnswerState<T> {
  const [attempt, setAttempt] = useState(0);
  const enabled = ask !== null;
  const run: Run = { key, attempt, enabled };
  const [shown, setShown] = useState<{ run: Run; record: AnswerRecord<T> }>({
    run,
    record: { settled: null, good: null },
  });
  const askRef = useRef(ask);

  // Render-time update: when the run changes, the settled result of the old run is forgotten
  // before the page is drawn, so an old answer is never drawn for a new run.
  let record = shown.record;
  if (shown.run.key !== key || shown.run.attempt !== attempt || shown.run.enabled !== enabled) {
    record = startRecord(shown.record, shown.run, run);
    setShown({ run, record });
  }

  useEffect(() => {
    askRef.current = ask;
  });

  useEffect(() => {
    const current = askRef.current;
    if (current === null) return undefined;
    return runQuestion(current, key, attempt, (settled) =>
      setShown((prev) => ({ run: prev.run, record: recordSettled(prev.record, settled) })),
    );
  }, [key, attempt, enabled]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return answerFor(record, run, retry);
}
