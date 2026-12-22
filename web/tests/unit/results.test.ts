import { describe, expect, it } from "vitest";

import { notConnected } from "@/lib/results/notConnected";
import type { Engine } from "@/lib/results/types";

/** A signal that is already aborted, as a page's signal is after the question was dropped. */
function abortedSignal(): AbortSignal {
  const controller = new AbortController();
  controller.abort();
  return controller.signal;
}

/** The six questions, each asked with the same state, so every method is covered. */
const questions: ReadonlyArray<(engine: Engine, signal: AbortSignal) => Promise<unknown>> = [
  (engine, signal) => engine.team({ team: null, slots: [], floor: [] }, signal),
  (engine, signal) => engine.swap({ team: null, slots: [], out: null, in: null }, signal),
  (engine, signal) =>
    engine.trade({ a: null, b: null, aOut: [], bOut: [], minutes: [] }, signal),
  (engine, signal) => engine.fit({ player: null, team: null }, signal),
  (engine, signal) => engine.era({ player: null, from: null, to: null }, signal),
  (engine, signal) =>
    engine.simulate(
      {
        home: { team: null, slots: [] },
        away: { team: null, slots: [] },
        seed: 42,
      },
      signal,
    ),
];

describe("notConnected answers every question with not_connected", () => {
  it.each(questions.map((ask, i) => [i, ask] as const))(
    "question %i resolves to the not_connected problem",
    async (_index, ask) => {
      const outcome = await ask(notConnected, new AbortController().signal);
      expect(outcome).toEqual({ ok: false, problem: { kind: "not_connected" } });
    },
  );
});

describe("notConnected drops a question whose signal is already aborted", () => {
  it.each(questions.map((ask, i) => [i, ask] as const))(
    "question %i rejects with an AbortError",
    async (_index, ask) => {
      const failure: unknown = await ask(notConnected, abortedSignal()).then(
        () => null,
        (cause: unknown) => cause,
      );
      expect(failure).toBeInstanceOf(DOMException);
      expect((failure as DOMException).name).toBe("AbortError");
    },
  );
});
