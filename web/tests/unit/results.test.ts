import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import teamsFile from "../fixtures/data/teams.json";
import { sampleEngine, sampleEngineWith } from "../fixtures/sampleEngine";
import type { EraState, SimState, SwapState, TeamState, TradeState } from "@/lib/state/url";
import { abortError, isAbortError } from "@/lib/results/abort";
import { notConnected } from "@/lib/results/notConnected";
import {
  answerFor,
  recordSettled,
  runQuestion,
  type Settled,
} from "@/lib/results/useAnswer";
import type { Engine, Estimate, Outcome } from "@/lib/results/types";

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

// ---------------------------------------------------------------- sample engine

const TEAM_ONE = teamsFile.teams[0];
if (TEAM_ONE === undefined) throw new Error("the fixture has no team 1");
/** Team 1's roster from the fixture, with its minutes (they add to 240). */
const roster = TEAM_ONE.roster;
const teamState: TeamState = { team: TEAM_ONE.id, slots: roster, floor: roster.slice(0, 5).map((s) => s.playerId) };
const rosterSwap: SwapState = { team: TEAM_ONE.id, slots: roster, out: 101, in: 112 };
const trade: TradeState = {
  a: 1,
  b: 2,
  aOut: [101],
  bOut: [112],
  minutes: [{ playerId: 101, minutes: 20 }],
};
const era: EraState = { player: 1001, from: "2010-11", to: "2023-24" };
const sim: SimState = {
  home: { team: 1, slots: roster },
  away: { team: 2, slots: roster },
  seed: 42,
};

/** Every estimate in an answer, with a name, so one loop checks them all. */
function estimatesOf(name: string, value: unknown): [string, Estimate][] {
  if (typeof value !== "object" || value === null) return [];
  const found: [string, Estimate][] = [];
  for (const [key, inner] of Object.entries(value)) {
    if (isEstimate(inner)) found.push([`${name}.${key}`, inner]);
    else found.push(...estimatesOf(`${name}.${key}`, inner));
  }
  return found;
}

function isEstimate(value: unknown): value is Estimate {
  return (
    typeof value === "object" &&
    value !== null &&
    "point" in value &&
    "lo" in value &&
    "hi" in value &&
    typeof value.point === "number" &&
    typeof value.lo === "number" &&
    typeof value.hi === "number"
  );
}

describe("the sample engine keeps the promises of the types", () => {
  const live = new AbortController().signal;

  it("puts every point between its low and high ends", async () => {
    const answers = [
      await (sampleEngine.team(teamState, live)),
      await (sampleEngine.swap(rosterSwap, live)),
      await (sampleEngine.trade(trade, live)),
      await (sampleEngine.fit({ player: 101, team: 1 }, live)),
      await (sampleEngine.era(era, live)),
      await (sampleEngine.simulate(sim, live)),
    ];
    for (const outcome of answers) {
      if (!outcome.ok) continue;
      for (const [name, estimate] of estimatesOf("answer", outcome.value)) {
        expect(estimate.lo, name).toBeLessThanOrEqual(estimate.point);
        expect(estimate.point, name).toBeLessThanOrEqual(estimate.hi);
      }
    }
  });

  it("keeps a change in the sign of after minus before", async () => {
    const outcome = await sampleEngine.swap(rosterSwap, live);
    if (!outcome.ok) throw new Error("the swap should have an answer");
    const { before, after, change } = outcome.value;
    for (const key of ["net", "ortg", "drtg"] as const) {
      const difference = after[key].point - before[key].point;
      expect(Math.sign(change[key].point), key).toBe(Math.sign(difference));
      expect(change[key].point, key).toBeCloseTo(difference, 9);
    }
  });

  it("gives the ratings the sizes the page is built for", async () => {
    const outcome = await sampleEngine.team(teamState, live);
    if (!outcome.ok) throw new Error("the team should have an answer");
    const { net, ortg, drtg } = outcome.value.ratings;
    expect(net.point).toBeGreaterThanOrEqual(-12);
    expect(net.point).toBeLessThanOrEqual(12);
    expect(net.hi - net.lo).toBeCloseTo(14, 9);
    expect(ortg.point).toBeGreaterThan(100);
    expect(ortg.point).toBeLessThan(130);
    expect(drtg.point).toBeGreaterThan(100);
    expect(drtg.point).toBeLessThan(130);
  });

  it("gives the fit multipliers between 0.9 and 1.1 as points", async () => {
    const outcome = await sampleEngine.fit({ player: 101, team: 1 }, live);
    if (!outcome.ok) throw new Error("the fit should have an answer");
    expect(outcome.value.stats.length).toBeGreaterThan(0);
    for (const { factor } of outcome.value.stats) {
      expect(factor.point).toBeGreaterThanOrEqual(0.9);
      expect(factor.point).toBeLessThanOrEqual(1.1);
    }
  });

  it("names the data tiers on every answer", async () => {
    const outcome = await sampleEngine.team(teamState, live);
    if (!outcome.ok) throw new Error("the team should have an answer");
    expect(outcome.value.tiers.length).toBeGreaterThan(0);
  });

  it("lists the margins ascending, one entry per point, adding up to the games", async () => {
    const outcome = await sampleEngine.simulate(sim, live);
    if (!outcome.ok) throw new Error("the simulation should have an answer");
    const { margins, games, homeWins, margin } = outcome.value;
    const points = margins.map((m) => m.margin);
    expect(points).toEqual([...points].sort((a, b) => a - b));
    expect(new Set(points).size).toBe(points.length);
    expect(margins.reduce((sum, m) => sum + m.games, 0)).toBe(games);
    const wonAtHome = margins.filter((m) => m.margin > 0).reduce((sum, m) => sum + m.games, 0);
    expect(homeWins).toBeCloseTo(wonAtHome / games, 9);
    expect(homeWins).toBeGreaterThanOrEqual(0);
    expect(homeWins).toBeLessThanOrEqual(1);
    expect(margin.lo).toBeLessThanOrEqual(margin.point);
    expect(margin.point).toBeLessThanOrEqual(margin.hi);
  });

  it("answers the same state with the same numbers, and a changed state with other numbers", async () => {
    const first = await sampleEngine.team(teamState, live);
    const again = await sampleEngine.team(teamState, live);
    expect(again).toEqual(first);
    const changed = await sampleEngine.team({ ...teamState, floor: [] }, live);
    expect(changed).not.toEqual(first);
  });
});

describe("the sample engine returns the problems the real engine will", () => {
  const live = new AbortController().signal;

  it("reports minutes that do not add up to 240", async () => {
    const slots = [46, 46, 46, 46, 46].map((minutes, i) => ({ playerId: 101 + i, minutes }));
    expect(await sampleEngine.team({ team: 1, slots, floor: [] }, live)).toEqual({
      ok: false,
      problem: { kind: "minutes_total", total: 230 },
    });
  });

  it("accepts a total within 0.05 of 240 and refuses one beyond it", async () => {
    const within = [48, 48, 48, 48, 47.5, 0.54].map((minutes, i) => ({ playerId: 101 + i, minutes }));
    const beyond = [48, 48, 48, 48, 47.5, 0.6].map((minutes, i) => ({ playerId: 101 + i, minutes }));
    expect((await sampleEngine.team({ team: 1, slots: within, floor: [] }, live)).ok).toBe(true);
    expect(await sampleEngine.team({ team: 1, slots: beyond, floor: [] }, live)).toMatchObject({
      ok: false,
      problem: { kind: "minutes_total" },
    });
  });

  it("reports a player above 48 minutes", async () => {
    const slots = [49, 48, 48, 48, 47].map((minutes, i) => ({ playerId: 101 + i, minutes }));
    expect(await sampleEngine.team({ team: 1, slots, floor: [] }, live)).toEqual({
      ok: false,
      problem: { kind: "minutes_player", playerId: 101, minutes: 49 },
    });
  });

  it("reports fewer than five players", async () => {
    const slots = [{ playerId: 101, minutes: 48 }, { playerId: 102, minutes: 48 }];
    expect(await sampleEngine.team({ team: 1, slots, floor: [] }, live)).toEqual({
      ok: false,
      problem: { kind: "too_few_players", count: 2 },
    });
  });

  it("reports a season the sample says was not recorded, and no other", async () => {
    expect(await sampleEngine.era({ player: 1001, from: "1995-96", to: "2023-24" }, live)).toEqual({
      ok: false,
      problem: { kind: "not_recorded", season: "1995-96" },
    });
    expect((await sampleEngine.era({ player: 1001, from: "2010-11", to: "2023-24" }, live)).ok).toBe(
      true,
    );
  });

  it("gives a null impact to a player with no rating, and a number to a rated one", async () => {
    const slots = [108, 101, 102, 103, 104].map((playerId) => ({ playerId, minutes: 48 }));
    const outcome = await sampleEngine.team({ team: 1, slots, floor: [] }, live);
    if (!outcome.ok) throw new Error("the team should have an answer");
    const impact = (id: number): unknown => outcome.value.players.find((p) => p.playerId === id)?.impact;
    expect(impact(108)).toBeNull();
    expect(impact(101)).not.toBeNull();
  });
});

describe("the sample engine's delay and failure respect the signal", () => {
  const state: TeamState = { team: 1, slots: [], floor: [] };

  it("stops a delayed answer as soon as its signal aborts", async () => {
    const engine = sampleEngineWith({ delayMs: 60_000 });
    const controller = new AbortController();
    const pending = engine.team(state, controller.signal).then(
      () => null,
      (cause: unknown) => cause,
    );
    controller.abort();
    const failure = await pending;
    expect(isAbortError(failure)).toBe(true);
  });

  it("rejects with an ordinary error, not an AbortError, when told to fail", async () => {
    const engine = sampleEngineWith({ fail: true });
    const failure: unknown = await engine.team(state, new AbortController().signal).then(
      () => null,
      (cause: unknown) => cause,
    );
    expect(failure).toBeInstanceOf(Error);
    expect(isAbortError(failure)).toBe(false);
  });

  it("drops a question whose signal is already aborted, before any delay", async () => {
    const engine = sampleEngineWith({ delayMs: 60_000 });
    const failure: unknown = await engine.team(state, abortedSignal()).then(
      () => null,
      (cause: unknown) => cause,
    );
    expect(isAbortError(failure)).toBe(true);
  });
});


// ---------------------------------------------------------------- normal build

/**
 * Checks the output of a normal build: no test page and no sample numbers in web/out.
 * It reads web/out, so it runs only against a fresh normal build. It is gated by
 * SIMNBA_NORMAL_BUILD=1 so that a plain `npm test` (which has no build) does not fail on it; with
 * the gate on, a missing build fails rather than passing. Run it as:
 *
 *   npm --prefix web run build && SIMNBA_NORMAL_BUILD=1 npm --prefix web test -- results
 *
 * A build:e2e output fails it, by design: it holds the test pages.
 */
const SAMPLE_MARKER = "simnba-sample-8c41e2";
const OUT = fileURLToPath(new URL("../../out/", import.meta.url));

/** Every file under a folder, found recursively. */
function filesUnder(folder: string): string[] {
  return readdirSync(folder, { withFileTypes: true }).flatMap((entry) => {
    const path = join(folder, entry.name);
    return entry.isDirectory() ? filesUnder(path) : [path];
  });
}

describe.runIf(process.env.SIMNBA_NORMAL_BUILD === "1")("a normal build", () => {
  it("is there to check", () => {
    expect(existsSync(join(OUT, "index.html")), "run npm --prefix web run build first").toBe(true);
  });

  it("has no test page folder", () => {
    expect(existsSync(join(OUT, "parts"))).toBe(false);
  });

  it("holds no sample engine text in any file", () => {
    for (const file of filesUnder(OUT)) {
      expect(readFileSync(file).includes(SAMPLE_MARKER), file).toBe(false);
    }
  });
});
