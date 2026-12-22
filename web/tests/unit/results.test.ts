import { describe, expect, it } from "vitest";

import { abortError } from "@/lib/results/abort";
import { notConnected } from "@/lib/results/notConnected";
import {
  answerFor,
  recordSettled,
  runQuestion,
  type Settled,
} from "@/lib/results/useAnswer";
import type { Engine, Outcome } from "@/lib/results/types";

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

/** A promise the test settles by hand, so the order of answers is the test's choice. */
function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (cause: unknown) => void;
} {
  let resolve: (value: T) => void = () => undefined;
  let reject: (cause: unknown) => void = () => undefined;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

/** Lets the pending promise callbacks run. */
async function settle(): Promise<void> {
  await new Promise<void>((done) => setTimeout(done, 0));
}

const RETRY = (): void => undefined;

describe("runQuestion reports only the answer that is still wanted", () => {
  it("reports a ready answer for the key it was asked with", async () => {
    const cell = deferred<Outcome<number>>();
    const reports: Settled<number>[] = [];
    runQuestion<number>(() => cell.promise, "a", 0, (s) => reports.push(s));
    cell.resolve({ ok: true, value: 7 });
    await settle();
    expect(reports).toEqual([{ key: "a", attempt: 0, result: { kind: "answer", outcome: { ok: true, value: 7 } } }]);
  });

  it("reports a problem as an answer, not as a failure", async () => {
    const reports: Settled<number>[] = [];
    runQuestion<number>(
      () => Promise.resolve({ ok: false, problem: { kind: "minutes_total", total: 230 } }),
      "a",
      0,
      (s) => reports.push(s),
    );
    await settle();
    expect(reports[0]?.result).toEqual({
      kind: "answer",
      outcome: { ok: false, problem: { kind: "minutes_total", total: 230 } },
    });
  });

  it("reports a rejection that is not an AbortError as a failure", async () => {
    const reports: Settled<number>[] = [];
    runQuestion<number>(() => Promise.reject(new Error("offline")), "a", 1, (s) => reports.push(s));
    await settle();
    expect(reports).toEqual([{ key: "a", attempt: 1, result: { kind: "error" } }]);
  });

  it("reports a question that throws before it returns a promise as a failure", async () => {
    const reports: Settled<number>[] = [];
    runQuestion<number>(
      () => {
        throw new Error("bug");
      },
      "a",
      0,
      (s) => reports.push(s),
    );
    await settle();
    expect(reports).toEqual([{ key: "a", attempt: 0, result: { kind: "error" } }]);
  });

  it("never reports an AbortError as a failure", async () => {
    const reports: Settled<number>[] = [];
    runQuestion<number>(() => Promise.reject(abortError()), "a", 0, (s) => reports.push(s));
    await settle();
    expect(reports).toEqual([]);
  });

  it("drops a late answer after its cancel, and aborts the question's signal", async () => {
    const cell = deferred<Outcome<number>>();
    const reports: Settled<number>[] = [];
    const seen: AbortSignal[] = [];
    const cancel = runQuestion<number>(
      (signal) => {
        seen.push(signal);
        return cell.promise;
      },
      "a",
      0,
      (s) => reports.push(s),
    );
    cancel();
    expect(seen[0]?.aborted).toBe(true);
    cell.resolve({ ok: true, value: 1 });
    await settle();
    expect(reports).toEqual([]);
  });

  it("drops a late failure after its cancel", async () => {
    const cell = deferred<Outcome<number>>();
    const reports: Settled<number>[] = [];
    const cancel = runQuestion<number>(() => cell.promise, "a", 0, (s) => reports.push(s));
    cancel();
    cell.reject(new Error("late"));
    await settle();
    expect(reports).toEqual([]);
  });
});

describe("recordSettled keeps the last good answer", () => {
  it("replaces the good answer only with a ready answer", () => {
    const first = recordSettled<number>({ settled: null, good: null }, {
      key: "a",
      attempt: 0,
      result: { kind: "answer", outcome: { ok: true, value: 3 } },
    });
    const problem = recordSettled(first, {
      key: "b",
      attempt: 0,
      result: { kind: "answer", outcome: { ok: false, problem: { kind: "not_connected" } } },
    });
    const failed = recordSettled(problem, { key: "c", attempt: 0, result: { kind: "error" } });
    expect(problem.good).toBe(3);
    expect(failed.good).toBe(3);
    expect(failed.settled).toEqual({ key: "c", attempt: 0, result: { kind: "error" } });
  });
});

describe("answerFor says what the page should show", () => {
  const ready = (key: string, attempt: number, value: number) => ({
    key,
    attempt,
    result: { kind: "answer" as const, outcome: { ok: true as const, value } },
  });

  it("is idle when no question is asked", () => {
    expect(answerFor({ settled: null, good: null }, { key: "a", attempt: 0, enabled: false }, RETRY))
      .toEqual({ status: "idle" });
  });

  it("is working with no previous answer before the first one arrives", () => {
    expect(answerFor({ settled: null, good: null }, { key: "a", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "working", previous: null });
  });

  it("is ready with the value for the current key and attempt", () => {
    const record = { settled: ready("a", 0, 9), good: 9 };
    expect(answerFor(record, { key: "a", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "ready", value: 9 });
  });

  it("is working with the last good answer while a new key is answered", () => {
    const record = { settled: ready("a", 0, 9), good: 9 };
    expect(answerFor(record, { key: "b", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "working", previous: 9 });
  });

  it("is working after a retry until the new attempt answers", () => {
    const record = { settled: ready("a", 0, 9), good: 9 };
    expect(answerFor(record, { key: "a", attempt: 1, enabled: true }, RETRY))
      .toEqual({ status: "working", previous: 9 });
  });

  it("is a problem for the current key when the engine says so", () => {
    const problem = { kind: "not_recorded" as const, season: "1995-96" };
    const record = {
      settled: { key: "a", attempt: 0, result: { kind: "answer" as const, outcome: { ok: false as const, problem } } },
      good: null,
    };
    expect(answerFor(record, { key: "a", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "problem", problem });
  });

  it("is failed with the retry for the current key", () => {
    const record = { settled: { key: "a", attempt: 0, result: { kind: "error" as const } }, good: null };
    const state = answerFor(record, { key: "a", attempt: 0, enabled: true }, RETRY);
    expect(state).toEqual({ status: "failed", retry: RETRY });
  });
});
