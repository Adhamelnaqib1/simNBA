import { useCallback, useEffect, useRef, useState } from "react";

import { DataError } from "./load";

/** Where a load stands. `retry` is only offered on error; the user's choices live in the URL. */
export type DataState<T> =
  | { status: "loading" }
  | { status: "error"; error: DataError; retry: () => void }
  | { status: "ready"; data: T };

/** The outcome of one attempt at one key. */
export interface Settled<T> {
  key: string;
  attempt: number;
  result: { ok: true; data: T } | { ok: false; error: DataError };
}

/** Anything a loader rejects with that is not a DataError is a bug, reported as invalid data. */
export function toDataError(cause: unknown): DataError {
  if (cause instanceof DataError) return cause;
  return new DataError("invalid", "", "The data could not be read.", { cause });
}

/**
 * Starts `load` for one key and attempt and reports its outcome through `report`. Returns the
 * cancel function: after it runs, the outcome is dropped, so a result that arrives late (after
 * the key changed or the component unmounted) never reaches the page.
 */
export function startLoad<T>(
  load: () => Promise<T>,
  key: string,
  attempt: number,
  report: (settled: Settled<T>) => void,
): () => void {
  let active = true;
  load().then(
    (data) => {
      if (active) report({ key, attempt, result: { ok: true, data } });
    },
    (cause: unknown) => {
      if (active) {
        report({ key, attempt, result: { ok: false, error: toDataError(cause) } });
      }
    },
  );
  return () => {
    active = false;
  };
}

/**
 * The state to show for the current key and attempt. A settled outcome counts only when both
 * still match; until then the page is loading.
 */
export function stateFor<T>(
  settled: Settled<T> | null,
  key: string,
  attempt: number,
  retry: () => void,
): DataState<T> {
  if (settled === null || settled.key !== key || settled.attempt !== attempt) {
    return { status: "loading" };
  }
  if (settled.result.ok) return { status: "ready", data: settled.result.data };
  return { status: "error", error: settled.result.error, retry };
}

/**
 * Runs `load` and reports loading, error or ready. Pass a `key` that changes when the request
 * changes (for example the season of an era load); the loader itself may be an inline arrow.
 * The state logic lives in `startLoad` and `stateFor`, which the tests call directly.
 */
export function useData<T>(load: () => Promise<T>, key = ""): DataState<T> {
  const [attempt, setAttempt] = useState(0);
  const [settled, setSettled] = useState<Settled<T> | null>(null);
  const loadRef = useRef(load);

  useEffect(() => {
    loadRef.current = load;
  });

  useEffect(
    () => startLoad(() => loadRef.current(), key, attempt, setSettled),
    [key, attempt],
  );

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  return stateFor(settled, key, attempt, retry);
}
