/**
 * The engine the site ships with until the maths is connected. It answers every question with
 * the same problem and calculates nothing, so a page shows the plain message and no number.
 */
import { abortError } from "@/lib/results/abort";
import type { Engine, Outcome } from "@/lib/results/types";

const NOT_CONNECTED: Outcome<never> = { ok: false, problem: { kind: "not_connected" } };

/** Resolves with not_connected, or rejects with an AbortError if the question was dropped first. */
function answer<T>(signal: AbortSignal): Promise<Outcome<T>> {
  if (signal.aborted) return Promise.reject(abortError());
  return Promise.resolve(NOT_CONNECTED);
}

export const notConnected: Engine = {
  team: (_state, signal) => answer(signal),
  swap: (_state, signal) => answer(signal),
  trade: (_state, signal) => answer(signal),
  fit: (_state, signal) => answer(signal),
  era: (_state, signal) => answer(signal),
  simulate: (_state, signal) => answer(signal),
};
