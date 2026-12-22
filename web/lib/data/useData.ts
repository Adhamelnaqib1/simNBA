import { useCallback, useEffect, useRef, useState } from "react";

import { DataError } from "./load";

/** Where a load stands. `retry` is only offered on error; the user's choices live in the URL. */
export type DataState<T> =
  | { status: "loading" }
  | { status: "error"; error: DataError; retry: () => void }
  | { status: "ready"; data: T };

interface Settled<T> {
  key: string;
  attempt: number;
  result: { ok: true; data: T } | { ok: false; error: DataError };
}

/** Anything a loader rejects with that is not a DataError is a bug, reported as invalid data. */
function toDataError(cause: unknown): DataError {
  if (cause instanceof DataError) return cause;
  return new DataError("invalid", "", "The data could not be read.", { cause });
}

/**
 * Runs `load` and reports loading, error or ready. Pass a `key` that changes when the request
 * changes (for example the season of an era load); the loader itself may be an inline arrow.
 * A result that arrives after the key changed, or after unmount, is ignored.
 */
export function useData<T>(load: () => Promise<T>, key = ""): DataState<T> {
  const [attempt, setAttempt] = useState(0);
  const [settled, setSettled] = useState<Settled<T> | null>(null);
  const loadRef = useRef(load);

  useEffect(() => {
    loadRef.current = load;
  });

  useEffect(() => {
    let active = true;
    loadRef.current().then(
      (data) => {
        if (active) setSettled({ key, attempt, result: { ok: true, data } });
      },
      (cause: unknown) => {
        if (active) {
          setSettled({ key, attempt, result: { ok: false, error: toDataError(cause) } });
        }
      },
    );
    return () => {
      active = false;
    };
  }, [key, attempt]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);

  if (settled === null || settled.key !== key || settled.attempt !== attempt) {
    return { status: "loading" };
  }
  if (settled.result.ok) return { status: "ready", data: settled.result.data };
  return { status: "error", error: settled.result.error, retry };
}
