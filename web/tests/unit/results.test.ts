import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import teamsFile from "../fixtures/data/teams.json";
import { sampleEngine, sampleEngineWith } from "../fixtures/sampleEngine";
import type {
  EraState,
  FitState,
  SeasonState,
  SimState,
  SwapState,
  TeamState,
  TradeState,
} from "@/lib/state/url";
import { abortError } from "@/lib/results/abort";
import { liveSource } from "@/lib/results/source";
import {
  answerFor,
  type AnswerRecord,
  recordSettled,
  type Run,
  runQuestion,
  type Settled,
  startRecord,
} from "@/lib/results/useAnswer";
import type { Engine, Estimate, Outcome, Problem } from "@/lib/results/types";

/** A signal that is already aborted, as a page's signal is after the question was dropped. */
function abortedSignal(): AbortSignal {
  const controller = new AbortController();
  controller.abort();
  return controller.signal;
}

/**
 * True for an AbortError. Checked by name, because an abort error from another realm (or a
 * polyfill) may not be an `instanceof` the local DOMException.
 */
function isAbortError(cause: unknown): boolean {
  return (
    typeof cause === "object" && cause !== null && "name" in cause && cause.name === "AbortError"
  );
}

/** The six questions, each asked with the same state, so every method is covered. */
const questions: ReadonlyArray<(engine: Engine, signal: AbortSignal) => Promise<unknown>> = [
  (engine, signal) => engine.team({ team: null, season: null, slots: [], floor: [] }, signal),
  (engine, signal) => engine.swap({ team: null, slots: [], out: null, in: null }, signal),
  (engine, signal) =>
    engine.trade({ a: null, b: null, aOut: [], bOut: [], minutes: [] }, signal),
  (engine, signal) => engine.fit({ player: null, team: null }, signal),
  (engine, signal) => engine.era({ player: null, from: null, to: null }, signal),
  (engine, signal) =>
    engine.simulate(
      {
        home: { team: null, season: null, slots: [] },
        away: { team: null, season: null, slots: [] },
        seed: 42,
      },
      signal,
    ),
];

describe("the live source answers with the real engine", () => {
  it.each(questions.map((ask, i) => [i, ask] as const))(
    "question %i answers an empty question as incomplete",
    async (_index, ask) => {
      const outcome = await ask(liveSource.engine, new AbortController().signal);
      expect(outcome).toEqual({ ok: false, problem: { kind: "incomplete" } });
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
    expect(reports).toEqual([
      { key: "a", attempt: 0, result: { kind: "answer", outcome: { ok: true, value: 7 } } },
    ]);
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

  it("reports a rejection as a failure, and keeps its cause", async () => {
    const cause = new Error("offline");
    const reports: Settled<number>[] = [];
    runQuestion<number>(() => Promise.reject(cause), "a", 1, (s) => reports.push(s));
    await settle();
    expect(reports).toEqual([{ key: "a", attempt: 1, result: { kind: "error", cause } }]);
  });

  it("reports a question that throws before it returns a promise as a failure, with its cause", async () => {
    const cause = new Error("bug");
    const reports: Settled<number>[] = [];
    runQuestion<number>(
      () => {
        throw cause;
      },
      "a",
      0,
      (s) => reports.push(s),
    );
    await settle();
    expect(reports).toEqual([{ key: "a", attempt: 0, result: { kind: "error", cause } }]);
  });

  it("reports an AbortError as a failure when its own signal did not cause it", async () => {
    const reports: Settled<number>[] = [];
    runQuestion<number>(() => Promise.reject(abortError()), "a", 0, (s) => reports.push(s));
    await settle();
    expect(reports.map((s) => s.result.kind)).toEqual(["error"]);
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

  it("drops a late failure after its cancel, including an AbortError", async () => {
    const cell = deferred<Outcome<number>>();
    const reports: Settled<number>[] = [];
    const cancel = runQuestion<number>(() => cell.promise, "a", 0, (s) => reports.push(s));
    cancel();
    cell.reject(abortError());
    await settle();
    expect(reports).toEqual([]);
  });
});

describe("recordSettled keeps the last good answer, with its key", () => {
  it("replaces the good answer only with a ready answer", () => {
    const first = recordSettled<number>({ settled: null, good: null }, {
      key: "a",
      attempt: 0,
      result: { kind: "answer", outcome: { ok: true, value: 3 } },
    });
    const problem = recordSettled(first, {
      key: "b",
      attempt: 0,
      result: { kind: "answer", outcome: { ok: false, problem: { kind: "incomplete" } } },
    });
    const failed = recordSettled(problem, {
      key: "c",
      attempt: 0,
      result: { kind: "error", cause: new Error("x") },
    });
    expect(problem.good).toEqual({ key: "a", value: 3 });
    expect(failed.good).toEqual({ key: "a", value: 3 });
    expect(failed.settled?.key).toBe("c");
  });
});

describe("startRecord forgets a settled result when the run changes", () => {
  const run = (key: string, attempt = 0, enabled = true): Run => ({ key, attempt, enabled });
  const withAnswer: AnswerRecord<number> = {
    settled: { key: "a", attempt: 0, result: { kind: "answer", outcome: { ok: true, value: 9 } } },
    good: { key: "a", value: 9 },
  };

  it("keeps the record while the run stays the same", () => {
    expect(startRecord(withAnswer, run("a"), run("a"))).toBe(withAnswer);
  });

  it("drops the settled result on a new key, and keeps the old answer as previous", () => {
    const next = startRecord(withAnswer, run("a"), run("b"));
    expect(next.settled).toBeNull();
    expect(next.good).toEqual({ key: "a", value: 9 });
  });

  it("shows working, never the old result, when an earlier key comes back", () => {
    const away = startRecord(withAnswer, run("a"), run("b"));
    const back = startRecord(away, run("b"), run("a"));
    expect(answerFor(back, run("a"), RETRY)).toEqual({
      status: "working",
      previous: { key: "a", value: 9 },
    });
  });

  it("drops the settled result on a retry", () => {
    expect(startRecord(withAnswer, run("a", 0), run("a", 1)).settled).toBeNull();
  });

  it("drops the previous answer when the question goes idle", () => {
    const idle = startRecord(withAnswer, run("a"), run("a", 0, false));
    expect(idle).toEqual({ settled: null, good: null });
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
    const record = { settled: ready("a", 0, 9), good: { key: "a", value: 9 } };
    expect(answerFor(record, { key: "a", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "ready", value: 9 });
  });

  it("is working with the last good answer and its key while a new key is answered", () => {
    const record = { settled: ready("a", 0, 9), good: { key: "a", value: 9 } };
    expect(answerFor(record, { key: "b", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "working", previous: { key: "a", value: 9 } });
  });

  it("is a problem for the current key when the engine says so", () => {
    const problem = { kind: "did_not_play" as const, playerId: 1001, season: "1995-96" };
    const record = {
      settled: {
        key: "a",
        attempt: 0,
        result: { kind: "answer" as const, outcome: { ok: false as const, problem } },
      },
      good: null,
    };
    expect(answerFor(record, { key: "a", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "problem", problem });
  });

  it("is failed with its cause and the retry for the current key", () => {
    const cause = new Error("offline");
    const record = { settled: { key: "a", attempt: 0, result: { kind: "error" as const, cause } }, good: null };
    expect(answerFor(record, { key: "a", attempt: 0, enabled: true }, RETRY))
      .toEqual({ status: "failed", cause, retry: RETRY });
  });
});

// ---------------------------------------------------------------- sample engine

const TEAM_ONE = teamsFile.teams[0];
const TEAM_TWO = teamsFile.teams[1];
if (TEAM_ONE === undefined || TEAM_TWO === undefined) {
  throw new Error("the fixture needs teams 1 and 2");
}
/** Team 1's roster from the fixture, with its minutes (they add to 240). */
const roster = TEAM_ONE.roster;
const FLOOR = [101, 102, 103, 104, 105];
const teamState: TeamState = { team: TEAM_ONE.id, season: null, slots: roster, floor: FLOOR };
const rosterSwap: SwapState = { team: TEAM_ONE.id, slots: roster, out: 101, in: 112 };
const trade: TradeState = {
  a: TEAM_ONE.id,
  b: TEAM_TWO.id,
  aOut: [101],
  bOut: [112],
  minutes: [{ playerId: 101, minutes: 20 }],
};
const era: EraState = { player: 1001, from: "2010-11", to: "2023-24" };
const fit: FitState = { player: 101, team: TEAM_ONE.id };
const sim: SimState = {
  home: { team: TEAM_ONE.id, season: null, slots: roster },
  away: { team: TEAM_TWO.id, season: null, slots: TEAM_TWO.roster },
  seed: 42,
};
const live = new AbortController().signal;

/** The answer, asserting first that it is not a problem. */
function valueOf<T>(outcome: Outcome<T>): T {
  expect(outcome.ok, JSON.stringify(outcome)).toBe(true);
  if (!outcome.ok) throw new Error("the answer is a problem");
  return outcome.value;
}

/** The problem, asserting first that there is one. */
function problemOf<T>(outcome: Outcome<T>): Problem {
  expect(outcome.ok, JSON.stringify(outcome)).toBe(false);
  if (outcome.ok) throw new Error("the answer is not a problem");
  return outcome.problem;
}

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
  it("puts every point between its low and high ends, in every answer", async () => {
    const values: unknown[] = [
      valueOf(await sampleEngine.team(teamState, live)),
      valueOf(await sampleEngine.swap(rosterSwap, live)),
      valueOf(await sampleEngine.trade(trade, live)),
      valueOf(await sampleEngine.fit(fit, live)),
      valueOf(await sampleEngine.era(era, live)),
      valueOf(await sampleEngine.simulate(sim, live)),
    ];
    for (const value of values) {
      for (const [name, estimate] of estimatesOf("answer", value)) {
        expect(estimate.lo, name).toBeLessThanOrEqual(estimate.point);
        expect(estimate.point, name).toBeLessThanOrEqual(estimate.hi);
      }
    }
  });

  it("names the data tiers on every answer", async () => {
    const tiers = [
      valueOf(await sampleEngine.team(teamState, live)).tiers,
      valueOf(await sampleEngine.swap(rosterSwap, live)).tiers,
      valueOf(await sampleEngine.trade(trade, live)).a.tiers,
      valueOf(await sampleEngine.trade(trade, live)).b.tiers,
      valueOf(await sampleEngine.fit(fit, live)).tiers,
      valueOf(await sampleEngine.era(era, live)).tiers,
      valueOf(await sampleEngine.simulate(sim, live)).tiers,
    ];
    for (const list of tiers) expect(list.length).toBeGreaterThan(0);
  });

  it("keeps a change in the sign of after minus before", async () => {
    const { before, after, change } = valueOf(await sampleEngine.swap(rosterSwap, live));
    for (const key of ["net", "ortg", "drtg"] as const) {
      const difference = after[key].point - before[key].point;
      expect(Math.sign(change[key].point), key).toBe(Math.sign(difference));
      expect(change[key].point, key).toBeCloseTo(difference, 9);
    }
  });

  it("makes net the offence minus the defence at the point, and sizes the ranges", async () => {
    const { net, ortg, drtg } = valueOf(await sampleEngine.team(teamState, live)).ratings;
    expect(net.point).toBeCloseTo(ortg.point - drtg.point, 9);
    expect(net.point).toBeGreaterThanOrEqual(-12);
    expect(net.point).toBeLessThanOrEqual(12);
    expect(net.hi - net.lo).toBeCloseTo(14, 9);
    expect(ortg.point).toBeGreaterThan(100);
    expect(ortg.point).toBeLessThan(130);
    expect(drtg.point).toBeGreaterThan(100);
    expect(drtg.point).toBeLessThan(130);
  });

  it("gives the fit multipliers between 0.9 and 1.1 as points", async () => {
    const { stats } = valueOf(await sampleEngine.fit(fit, live));
    expect(stats.length).toBeGreaterThan(0);
    for (const { factor } of stats) {
      expect(factor.point).toBeGreaterThanOrEqual(0.9);
      expect(factor.point).toBeLessThanOrEqual(1.1);
    }
  });

  it("lists the margins ascending, one entry per point, with no game at margin 0", async () => {
    const { margins, games } = valueOf(await sampleEngine.simulate(sim, live));
    const points = margins.map((m) => m.margin);
    expect(points).toEqual([...points].sort((a, b) => a - b));
    expect(new Set(points).size).toBe(points.length);
    expect(margins.reduce((sum, m) => sum + m.games, 0)).toBe(games);
    expect(margins.find((m) => m.margin === 0)?.games).toBe(0);
  });

  it("gives a home win share that agrees with the margins and has a range", async () => {
    const { homeWins, margins, games } = valueOf(await sampleEngine.simulate(sim, live));
    const won = margins.filter((m) => m.margin > 0).reduce((sum, m) => sum + m.games, 0);
    expect(homeWins.point).toBeCloseTo(won / games, 9);
    expect(homeWins.lo).toBeGreaterThanOrEqual(0);
    expect(homeWins.hi).toBeLessThanOrEqual(1);
    expect(homeWins.hi).toBeGreaterThan(homeWins.lo);
  });

  it("gives back the seed it was asked with, not a fixed one", async () => {
    // Several seeds, none of them the only one a fixed value could match.
    for (const seed of [42, 3, 7]) {
      const answer = valueOf(await sampleEngine.simulate({ ...sim, seed }, live));
      expect(answer.seed).toBe(seed);
    }
  });

  it("uses both real and sampled lineups across states", async () => {
    const kinds = new Set<string>();
    for (let seed = 1; seed <= 12; seed += 1) {
      const { lineups } = valueOf(await sampleEngine.simulate({ ...sim, seed }, live));
      kinds.add(lineups.home);
      kinds.add(lineups.away);
    }
    expect([...kinds].sort()).toEqual(["real", "sampled"]);
  });

  it("gives a usage total and a signed effect, and always for five known players", async () => {
    const floors = [FLOOR, [101, 102, 103, 104, 106], [110, 111, 105, 104, 103]];
    for (const floor of floors) {
      const { fiveUsage } = valueOf(await sampleEngine.team({ ...teamState, floor }, live));
      expect(fiveUsage, floor.join(",")).not.toBeNull();
      if (fiveUsage === null) throw new Error("fiveUsage should be known");
      if (fiveUsage.total > 1) expect(fiveUsage.effect).toBeLessThan(0);
      if (fiveUsage.total < 1) expect(fiveUsage.effect).toBeGreaterThan(0);
    }
  });

  it("gives an aboveReal that is true in some rows and false in others", async () => {
    const flags: boolean[] = [];
    for (let player = 1001; player <= 1020; player += 1) {
      const { rows } = valueOf(await sampleEngine.era({ player, from: "2010-11", to: "2023-24" }, live));
      for (const row of rows) {
        if (row.translated === null) expect(row.aboveReal).toBe(false);
        flags.push(row.aboveReal);
      }
    }
    expect(flags).toContain(true);
    expect(flags).toContain(false);
  });

  it("gives one stat no value on either side, for a season that did not record it", async () => {
    const { rows } = valueOf(await sampleEngine.era(era, live));
    const stl = rows.find((row) => row.stat === "stl");
    expect(stl).toMatchObject({ then: null, translated: null, aboveReal: false });
  });

  it("each trade side lists only its own roster after the trade, not the other team's", async () => {
    // Team one keeps 108 (unrated) and takes in 112 (rated). Team two keeps 119 (unrated).
    const { a, b } = valueOf(await sampleEngine.trade(trade, live));
    expect(a.unrated).toEqual([108]);
    expect(b.unrated).toEqual([119]);
  });

  it("lists an unrated player who comes in by a swap", async () => {
    // 119 plays for team two, so the player comes in to team one from outside it.
    const swap = valueOf(await sampleEngine.swap({ ...rosterSwap, in: 119 }, live));
    expect(swap.unrated).toContain(119);
  });

  it("names the unrated players in a swap and in a simulation", async () => {
    const swap = valueOf(await sampleEngine.swap({ ...rosterSwap, out: 108 }, live));
    expect(swap.unrated).toContain(108);
    expect(valueOf(await sampleEngine.simulate(sim, live)).unrated).toContain(108);
  });

  it("lists every unrated player in the answer's rosters, not only the ones who move", async () => {
    // 108 stays on team one and 119 stays on team two; neither is in the move.
    expect(valueOf(await sampleEngine.swap(rosterSwap, live)).unrated).toContain(108);
    const { a, b } = valueOf(await sampleEngine.trade(trade, live));
    expect(a.unrated).toEqual(expect.arrayContaining([108]));
    expect(b.unrated).toEqual(expect.arrayContaining([119]));
  });

  it("puts a player with no rating at a null impact, and a rated one a number", async () => {
    const slots = [108, 101, 102, 103, 104].map((playerId) => ({ playerId, minutes: 48 }));
    const { players } = valueOf(await sampleEngine.team({ team: 1, season: null, slots, floor: [] }, live));
    const impact = (id: number): unknown => players.find((p) => p.playerId === id)?.impact;
    expect(impact(108)).toBeNull();
    expect(impact(101)).not.toBeNull();
  });

  it("answers the same state with the same numbers, and a changed state with other numbers", async () => {
    const first = await sampleEngine.team(teamState, live);
    expect(await sampleEngine.team(teamState, live)).toEqual(first);
    const changed = await sampleEngine.team({ ...teamState, floor: [] }, live);
    expect(changed).not.toEqual(first);
  });
});

describe("the sample engine returns the problems the real engine will", () => {
  const five = (
    minutes: number[],
    ids = [101, 102, 103, 104, 105, 106],
  ): { playerId: number; minutes: number }[] => minutes.map((m, i) => ({ playerId: ids[i] ?? 0, minutes: m }));

  it("reports minutes that do not add up to 240", async () => {
    const slots = five([46, 46, 46, 46, 46]);
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots, floor: [] }, live))).toEqual({
      kind: "minutes_total",
      total: 230,
    });
  });

  it("accepts a total within 0.05 of 240 and refuses one beyond it", async () => {
    const within = five([48, 48, 48, 48, 47.5, 0.54]);
    const beyond = five([48, 48, 48, 48, 47.5, 0.6]);
    valueOf(await sampleEngine.team({ team: 1, season: null, slots: within, floor: [] }, live));
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots: beyond, floor: [] }, live)).kind).toBe(
      "minutes_total",
    );
  });

  it("reports a player above 48 minutes", async () => {
    const slots = five([49, 48, 48, 48, 47]);
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots, floor: [] }, live))).toEqual({
      kind: "minutes_player",
      playerId: 101,
      minutes: 49,
    });
  });

  it("refuses NaN and negative minutes as minutes outside 0 to 48", async () => {
    const nan = five([NaN, 48, 48, 48, 48]);
    const negative = five([-1, 48, 48, 48, 48]);
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots: nan, floor: [] }, live)).kind).toBe(
      "minutes_player",
    );
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots: negative, floor: [] }, live))).toEqual({
      kind: "minutes_player",
      playerId: 101,
      minutes: -1,
    });
  });

  it("reports fewer than five players", async () => {
    const slots = [{ playerId: 101, minutes: 48 }, { playerId: 102, minutes: 48 }];
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots, floor: [] }, live))).toEqual({
      kind: "too_few_players",
      count: 2,
    });
  });

  it("reports a swap's outgoing player who is not on the roster as unknown", async () => {
    expect(problemOf(await sampleEngine.swap({ ...rosterSwap, out: 112 }, live))).toEqual({
      kind: "unknown_player",
      playerId: 112,
    });
  });

  it("reports a swap's incoming player who is already on the roster as a duplicate", async () => {
    expect(problemOf(await sampleEngine.swap({ ...rosterSwap, in: 102 }, live))).toEqual({
      kind: "duplicate_player",
      playerId: 102,
    });
  });

  it("reports a swap's incoming player the data does not know as unknown", async () => {
    expect(problemOf(await sampleEngine.swap({ ...rosterSwap, in: 999 }, live))).toEqual({
      kind: "unknown_player",
      playerId: 999,
    });
  });

  it("reports a player listed twice as a duplicate", async () => {
    const slots = five([48, 48, 48, 48, 48], [101, 101, 102, 103, 104]);
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots, floor: [] }, live))).toEqual({
      kind: "duplicate_player",
      playerId: 101,
    });
  });

  it("reports a player the data does not know", async () => {
    const slots = five([48, 48, 48, 48, 48], [101, 102, 103, 104, 999]);
    expect(problemOf(await sampleEngine.team({ team: 1, season: null, slots, floor: [] }, live))).toEqual({
      kind: "unknown_player",
      playerId: 999,
    });
  });

  it("says incomplete when something is not chosen", async () => {
    expect(problemOf(await sampleEngine.team({ team: null, season: null, slots: [], floor: [] }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.swap({ ...rosterSwap, out: null }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.trade({ ...trade, b: null }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.era({ ...era, from: null }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.simulate({ ...sim, away: { team: null, season: null, slots: [] } }, live))).toEqual({
      kind: "incomplete",
    });
  });

  it("answers a team with no base team when its roster is a full 240 minutes", async () => {
    valueOf(await sampleEngine.team({ team: null, season: null, slots: roster, floor: [] }, live));
    valueOf(await sampleEngine.swap({ ...rosterSwap, team: null }, live));
    valueOf(
      await sampleEngine.simulate(
        {
          home: { team: null, season: null, slots: roster },
          away: { team: null, season: null, slots: TEAM_TWO.roster },
          seed: 42,
        },
        live,
      ),
    );
  });

  it("reports no player data for the one fixed player in the system fit", async () => {
    expect(problemOf(await sampleEngine.fit({ player: 108, team: 1 }, live))).toEqual({
      kind: "no_player_data",
      playerId: 108,
    });
  });

  it("needs both a player and a team for the system fit", async () => {
    expect(problemOf(await sampleEngine.fit({ player: 101, team: null }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.fit({ player: null, team: 1 }, live))).toEqual({
      kind: "incomplete",
    });
  });

  it("reports a player the data does not know in the system fit", async () => {
    expect(problemOf(await sampleEngine.fit({ player: 999, team: 1 }, live))).toEqual({
      kind: "unknown_player",
      playerId: 999,
    });
  });

  it("reports a start season the player did not play", async () => {
    const didNotPlay = { kind: "did_not_play", playerId: 1001, season: "1995-96" };
    expect(problemOf(await sampleEngine.era({ ...era, from: "1995-96" }, live))).toEqual(didNotPlay);
  });

  it("answers a move into a season the player did not play, since any season can be the target", async () => {
    valueOf(await sampleEngine.era({ player: 1001, from: "2023-24", to: "1995-96" }, live));
  });

  it("says incomplete for a trade with nobody moving, or with the same team on both sides", async () => {
    expect(problemOf(await sampleEngine.trade({ ...trade, aOut: [], bOut: [] }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.trade({ ...trade, b: TEAM_ONE.id }, live))).toEqual({
      kind: "incomplete",
    });
  });

  it("reports a player the data does not know in a trade", async () => {
    expect(problemOf(await sampleEngine.trade({ ...trade, aOut: [999] }, live))).toEqual({
      kind: "unknown_player",
      playerId: 999,
    });
  });

  it("reports a player who is not on the team the player leaves", async () => {
    // 112 plays for team two, so team one cannot send that player out.
    expect(problemOf(await sampleEngine.trade({ ...trade, aOut: [112], bOut: [] }, live))).toEqual({
      kind: "unknown_player",
      playerId: 112,
    });
    expect(problemOf(await sampleEngine.trade({ ...trade, aOut: [], bOut: [101] }, live))).toEqual({
      kind: "unknown_player",
      playerId: 101,
    });
  });

  it("reports a player listed twice in a trade as a duplicate", async () => {
    expect(problemOf(await sampleEngine.trade({ ...trade, bOut: [101] }, live))).toEqual({
      kind: "duplicate_player",
      playerId: 101,
    });
    expect(problemOf(await sampleEngine.trade({ ...trade, aOut: [101, 101] }, live))).toEqual({
      kind: "duplicate_player",
      playerId: 101,
    });
  });

  it("checks the minutes of every player in a trade and names the side they join", async () => {
    const slots = [{ playerId: 112, minutes: 49 }];
    expect(problemOf(await sampleEngine.trade({ ...trade, minutes: slots }, live))).toEqual({
      kind: "minutes_player",
      playerId: 112,
      minutes: 49,
      side: "a",
    });
  });

  it("checks the roster a trade leaves each team with", async () => {
    const aOut = roster.map((slot) => slot.playerId);
    expect(problemOf(await sampleEngine.trade({ ...trade, aOut }, live))).toEqual({
      kind: "too_few_players",
      count: 1,
      side: "a",
    });
  });

  it("checks the roster of a swap", async () => {
    const slots = [{ playerId: 101, minutes: 48 }, { playerId: 102, minutes: 48 }];
    expect(problemOf(await sampleEngine.swap({ ...rosterSwap, slots }, live))).toEqual({
      kind: "too_few_players",
      count: 2,
    });
  });

  it("reports a player on both sides of a simulation as a duplicate, after each roster's own checks", async () => {
    // Team one's first player is on both sides here, so the simulation names that player.
    const away = { team: TEAM_TWO.id, season: null, slots: roster };
    expect(problemOf(await sampleEngine.simulate({ ...sim, away }, live))).toEqual({
      kind: "duplicate_player",
      playerId: 101,
    });
    // A roster with its own fault is reported as that fault, not as a shared player.
    const broken = { team: TEAM_TWO.id, season: null, slots: five([49, 48, 48, 48, 47], [101, 102, 103, 104, 105]) };
    expect(problemOf(await sampleEngine.simulate({ ...sim, away: broken }, live)).kind).toBe(
      "minutes_player",
    );
  });

  it("checks the away roster of a simulation and names the side", async () => {
    const away = { team: TEAM_ONE.id, season: null, slots: five([49, 48, 48, 48, 47]) };
    expect(problemOf(await sampleEngine.simulate({ ...sim, away }, live))).toEqual({
      kind: "minutes_player",
      playerId: 101,
      minutes: 49,
      side: "away",
    });
  });

  it("checks the home roster of a simulation and names the side", async () => {
    const home = { team: TEAM_ONE.id, season: null, slots: five([49, 48, 48, 48, 47]) };
    expect(problemOf(await sampleEngine.simulate({ ...sim, home }, live))).toEqual({
      kind: "minutes_player",
      playerId: 101,
      minutes: 49,
      side: "home",
    });
  });
});

describe("the sample engine's delay and failure respect the signal", () => {
  const state: TeamState = { team: 1, season: null, slots: [], floor: [] };

  it("stops a delayed answer as soon as its signal aborts", async () => {
    const engine = sampleEngineWith({ delayMs: 60_000 });
    const controller = new AbortController();
    const pending = engine.team(state, controller.signal).then(
      () => null,
      (cause: unknown) => cause,
    );
    controller.abort();
    expect(isAbortError(await pending)).toBe(true);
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
 * Checks the output of a normal build: no test page, no sample numbers and no fixture data in
 * web/out. It reads web/out, so it runs only against a fresh normal build. It is gated by
 * SIMNBA_NORMAL_BUILD=1, which `npm run build` sets in its postbuild step, so a plain `npm test`
 * (with no build) skips it. With the gate on, a missing build fails rather than passing.
 * Run it by hand as:
 *
 *   npm --prefix web run build && SIMNBA_NORMAL_BUILD=1 npm --prefix web test -- results -t "normal build"
 *
 * A build:e2e output fails it, by design: it holds the test pages.
 */
const SAMPLE_MARKER = "simnba-sample-8c41e2";
const OUT = fileURLToPath(new URL("../../out/", import.meta.url));
const SAMPLE_ENGINE = fileURLToPath(new URL("../fixtures/sampleEngine.ts", import.meta.url));
const FIXTURE_PLAYERS = fileURLToPath(new URL("../fixtures/data/players.json", import.meta.url));

/** The words of the removed state: "not connected" and its code name "not_connected". */
const NOT_CONNECTED = /not[ _]connected/i;

/** Every file under a folder, found recursively. */
function filesUnder(folder: string): string[] {
  return readdirSync(folder, { withFileTypes: true }).flatMap((entry) => {
    const path = join(folder, entry.name);
    return entry.isDirectory() ? filesUnder(path) : [path];
  });
}

/** The names of the fixture players, which the site must never show. */
function fixtureNames(): string[] {
  const file = JSON.parse(readFileSync(FIXTURE_PLAYERS, "utf8")) as { players: { name: string }[] };
  return file.players.map((player) => player.name);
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

  it("holds no not-connected wording in any file", () => {
    // The site is connected to the real engine, so the removed state's words must not ship.
    for (const file of filesUnder(OUT)) {
      expect(NOT_CONNECTED.test(readFileSync(file, "utf8")), file).toBe(false);
    }
  });

  it("holds no fixture player's name in any file", () => {
    const names = fixtureNames();
    expect(names.length).toBeGreaterThan(0);
    for (const file of filesUnder(OUT)) {
      const text = readFileSync(file);
      for (const name of names) {
        expect(text.includes(name), `${name} in ${file}`).toBe(false);
      }
    }
  });

  it("still carries the marker in the sample engine, so the check above cannot pass by accident", () => {
    expect(readFileSync(SAMPLE_ENGINE, "utf8").includes(SAMPLE_MARKER)).toBe(true);
  });
});

describe("the season sample answers like the real season answer will", () => {
  const live = new AbortController().signal;
  const state: SeasonState = {
    team: 2,
    season: "2025-26",
    slots: [],
    floor: [],
    in: "2012-13",
    replaces: 3,
    seed: 9,
  };

  it("is incomplete until a team and a season to play are chosen", async () => {
    expect(problemOf(await sampleEngine.season({ ...state, team: null }, live))).toEqual({
      kind: "incomplete",
    });
    expect(problemOf(await sampleEngine.season({ ...state, in: null }, live))).toEqual({
      kind: "incomplete",
    });
  });

  it("echoes the seed it was asked with", async () => {
    expect(valueOf(await sampleEngine.season(state, live)).seed).toBe(9);
  });

  it("builds exactly the replaced team's row", async () => {
    const answer = valueOf(await sampleEngine.season(state, live));
    expect(answer.table.filter((row) => row.built).map((row) => row.teamId)).toEqual([3]);
  });

  it("agrees with the season fixture: six games, two teams per conference, totals that add up", async () => {
    const answer = valueOf(await sampleEngine.season(state, live));
    expect(answer.games).toBe(6);
    expect(answer.table).toHaveLength(4);
    const means = answer.table.reduce((sum, row) => sum + row.wins.point, 0);
    expect(means).toBeCloseTo(12, 9);
    for (const conf of ["East", "West"] as const) {
      expect(answer.table.filter((row) => row.conf === conf)).toHaveLength(2);
    }
    const counted = answer.winCounts.reduce((sum, row) => sum + row.seasons, 0);
    expect(counted).toBe(answer.seasons);
    for (const row of answer.winCounts) {
      expect(row.wins).toBeGreaterThanOrEqual(0);
      expect(row.wins).toBeLessThanOrEqual(answer.games);
    }
    for (const row of answer.table) {
      expect(row.wins.lo).toBeGreaterThanOrEqual(0);
      expect(row.wins.hi).toBeLessThanOrEqual(answer.games);
    }
    expect(answer.place.average).toBeGreaterThanOrEqual(1);
    expect(answer.place.average).toBeLessThanOrEqual(2);
    expect(answer.place.topEight).toBe(1);
  });

  it("the live season answer is connected: an unfinished choice is incomplete, with no file asked for", async () => {
    expect(problemOf(await liveSource.engine.season({ ...state, team: null }, live))).toEqual({
      kind: "incomplete",
    });
  });
});
