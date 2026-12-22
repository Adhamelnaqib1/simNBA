import { useCallback, useEffect, useRef, useState } from "react";

import { isAbortError } from "@/lib/results/abort";
import type { Outcome, Problem } from "@/lib/results/types";

/** Asks the engine one question. The signal aborts when the question is dropped. */
export type Question<T> = (signal: AbortSignal) => Promise<Outcome<T>>;

/** What the page shows. `previous` is the last good answer, so a page can keep it on screen. */
export type AnswerState<T> =
  | { status: "idle" }
  | { status: "working"; previous: T | null }
  | { status: "problem"; problem: Problem }
  | { status: "failed"; retry: () => void }
  | { status: "ready"; value: T };

/** How one question ended. A rejection that is not an abort is an error, not an answer. */
export type Result<T> = { kind: "answer"; outcome: Outcome<T> } | { kind: "error" };

/** The outcome of one attempt at one key. */
export interface Settled<T> {
  key: string;
  attempt: number;
  result: Result<T>;
}

/** The last settled attempt, and the last good answer (kept across keys and retries). */
export interface AnswerRecord<T> {
  settled: Settled<T> | null;
  good: T | null;
}

/** The question the page wants now. `enabled` is false when there is nothing to ask. */
export interface Request {
  key: string;
  attempt: number;
  enabled: boolean;
}

/**
 * Starts `ask` for one key and attempt and reports how it ended through `report`. Returns the
 * cancel function: it aborts the question's signal, and after it runs nothing is reported, so an
 * answer that arrives late (after the key changed or the page unmounted) never reaches the page.
 * An AbortError is never reported: it means the question was dropped on purpose.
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
      if (!controller.signal.aborted && !isAbortError(cause)) {
        report({ key, attempt, result: { kind: "error" } });
      }
    },
  );
  return () => controller.abort();
}

/** Stores a settled attempt; a ready answer also becomes the last good one. */
export function recordSettled<T>(record: AnswerRecord<T>, settled: Settled<T>): AnswerRecord<T> {
  const { result } = settled;
  if (result.kind === "answer" && result.outcome.ok) {
    return { settled, good: result.outcome.value };
  }
  return { settled, good: record.good };
}

/**
 * The state to show for the request. A settled attempt counts only when its key and attempt both
 * match; until then the page is working and keeps the last good answer.
 */
export function answerFor<T>(
  record: AnswerRecord<T>,
  request: Request,
  retry: () => void,
): AnswerState<T> {
  if (!request.enabled) return { status: "idle" };
  const { settled } = record;
  if (settled === null || settled.key !== request.key || settled.attempt !== request.attempt) {
    return { status: "working", previous: record.good };
  }
  const { result } = settled;
  if (result.kind === "error") return { status: "failed", retry };
  if (!result.outcome.ok) return { status: "problem", problem: result.outcome.problem };
  return { status: "ready", value: result.outcome.value };
}

/**
 * Asks the engine `ask` for `key` and reports idle, working, problem, failed or ready. A new key
 * (or a retry) aborts the running question; `null` means there is nothing to ask. The state
 * logic lives in `runQuestion`, `recordSettled` and `answerFor`, which the tests call directly.
 */
export function useAnswer<T>(ask: Question<T> | null, key: string): AnswerState<T> {
  const [attempt, setAttempt] = useState(0);
  const [record, setRecord] = useState<AnswerRecord<T>>({ settled: null, good: null });
  const askRef = useRef(ask);
  const enabled = ask !== null;

  useEffect(() => {
    askRef.current = ask;
  });

  useEffect(() => {
    const current = askRef.current;
    if (current === null) return undefined;
    return runQuestion(current, key, attempt, (settled) =>
      setRecord((prev) => recordSettled(prev, settled)),
    );
  }, [key, attempt, enabled]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return answerFor(record, { key, attempt, enabled }, retry);
}
