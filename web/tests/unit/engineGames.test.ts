/**
 * The engine's trade and simulator answers, over the real loaders and the fixture files (through a
 * fake network). Each answer is checked against direct calls of the lib/model and lib/state
 * functions, and the numbers that matter are worked out by hand in the comments.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { createGamesEngine } from "@/lib/engine/games";
import {
  DATA_BASE,
  type DataIo,
  type DataLoaders,
  type Draws,
  createDataLoaders,
} from "@/lib/data/load";
import type { League, Meta, PlayersFile, TeamsFile } from "@/lib/data/types";
import { type RatingTable, changeBetween, projectTeam } from "@/lib/model/project";
import type { Outcome, Problem, TradeAnswer } from "@/lib/results/types";
import { pairRosters } from "@/lib/state/pairRosters";
import { minutesAfterTrade } from "@/lib/state/tradeMinutes";
import type { TradeState } from "@/lib/state/url";

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));

/** Options of the fake network: replaced files, a gate every request waits for. */
interface FixtureOptions {
  readonly files?: Readonly<Record<string, unknown>>;
  readonly gate?: Promise<void>;
}

/** Loaders over the fixture files, with the requests they make recorded. */
function fixtureData(options: FixtureOptions = {}): DataLoaders {
  const io: DataIo = {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      if (options.gate !== undefined) await options.gate;
      const replaced = options.files?.[file];
      if (replaced !== undefined) {
        return new Response(JSON.stringify(replaced), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      const path = `${FIXTURE_DIR}${file}`;
      if (!existsSync(path)) return new Response(null, { status: 404 });
      return new Response(new Uint8Array(readFileSync(path)), { status: 200 });
    },
  };
  return createDataLoaders(io);
}

/** The fixture file, read as the loaders read it. */
function fixtureJson<T>(file: string): T {
  return JSON.parse(readFileSync(`${FIXTURE_DIR}${file}`, "utf8")) as T;
}

const PLAYERS = fixtureJson<PlayersFile>("players.json");
const LEAGUE = fixtureJson<League>("league.json");
const TEAMS = fixtureJson<TeamsFile>("teams.json");
const META = fixtureJson<Meta>("meta.json");

/** The simulator must not run for a trade: a call to it is a failure. */
const unusedRun = (): Promise<never> => Promise.reject(new Error("the simulator should not run"));

function tradeState(overrides: Partial<TradeState>): TradeState {
  return { a: 1, b: 2, aOut: [], bOut: [], minutes: [], ...overrides };
}

function tableOf(players: PlayersFile, draws: Draws): RatingTable {
  return { players: new Map(players.players.map((p) => [p.id, p])), draws };
}

async function directTable(data: DataLoaders): Promise<RatingTable> {
  return tableOf(await data.loadPlayers(), await data.loadDraws());
}

function expectProblem<T>(outcome: Outcome<T>, problem: Problem): void {
  expect(outcome).toEqual({ ok: false, problem });
}

function valueOf<T>(outcome: Outcome<T>): T {
  if (!outcome.ok) throw new Error(`expected an answer, got ${JSON.stringify(outcome.problem)}`);
  return outcome.value;
}

/** Runs the trade question on the fixture files. */
async function trade(state: TradeState, options: FixtureOptions = {}): Promise<Outcome<TradeAnswer>> {
  const engine = createGamesEngine(fixtureData(options), unusedRun);
  return engine.trade(state, new AbortController().signal);
}

describe("the trade answer", () => {
  it("is incomplete while a team is not chosen", async () => {
    expectProblem(await trade(tradeState({ a: null, aOut: [101] })), { kind: "incomplete" });
    expectProblem(await trade(tradeState({ b: null, aOut: [101] })), { kind: "incomplete" });
  });

  it("is incomplete while nobody moves", async () => {
    expectProblem(await trade(tradeState({})), { kind: "incomplete" });
  });

  it("works out an equal trade like any other, with the team's own players", async () => {
    // Team 1 against itself: both sides keep every player, 101 leaves team a and cannot join
    // team b again, so team b's roster and projection do not change.
    const state = tradeState({ b: 1, aOut: [101] });
    const outcome = valueOf(await trade(state));
    const pair = pairRosters(TEAMS, PLAYERS.players, 1, 1);
    const afterA = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "a");
    expect(afterA.map((slot) => slot.playerId)).not.toContain(101);
    expect(outcome.a.after).toEqual(projectTeam(afterA, await directTable(fixtureData()), LEAGUE));
    // Team b's players are unchanged, but replaceSlots settles minutes to tenths, so the change is
    // a rounding amount (-0.006 here) and not exactly 0.
    for (const rating of [outcome.b.change.net, outcome.b.change.ortg, outcome.b.change.drtg]) {
      expect(Math.abs(rating.point)).toBeLessThan(0.05);
    }
  });

  it("names a player listed twice before a player who is not on his roster", async () => {
    // 112 plays for team 2, not team 1, but the duplicate 101 is named first.
    const outcome = await trade(tradeState({ aOut: [112, 101, 101] }));
    expectProblem(outcome, { kind: "duplicate_player", playerId: 101 });
  });

  it("names a player listed in both lists as a duplicate", async () => {
    expectProblem(await trade(tradeState({ aOut: [101], bOut: [101] })), {
      kind: "duplicate_player",
      playerId: 101,
    });
  });

  it("names a player who is not on the roster of the team he leaves", async () => {
    expectProblem(await trade(tradeState({ aOut: [112] })), { kind: "unknown_player", playerId: 112 });
    expectProblem(await trade(tradeState({ bOut: [101] })), { kind: "unknown_player", playerId: 101 });
  });

  it("names a player who played for both teams only with the team he played for last", async () => {
    // Player 107 is on teams 1 and 3; his last team is 3, so team 1 does not have him to trade.
    expectProblem(await trade(tradeState({ a: 1, b: 3, aOut: [107] })), {
      kind: "unknown_player",
      playerId: 107,
    });
  });

  it("names a hand-set minute over 48 for the side he ends on", async () => {
    // 112 leaves team b and joins team a, so he ends on side a; 50 minutes are outside 0 to 48.
    const outcome = await trade(
      tradeState({ aOut: [101], bOut: [112], minutes: [{ playerId: 112, minutes: 50 }] }),
    );
    expectProblem(outcome, { kind: "minutes_player", playerId: 112, minutes: 50, side: "a" });
  });

  it("names a hand-set minute below 0 for a player who stays on team a", async () => {
    const outcome = await trade(
      tradeState({ aOut: [101], bOut: [112], minutes: [{ playerId: 102, minutes: -1 }] }),
    );
    expectProblem(outcome, { kind: "minutes_player", playerId: 102, minutes: -1, side: "a" });
  });

  it("names a hand-set minute outside 0 to 48 for a player who ends on neither side without a side", async () => {
    // Player 133 is on team 4, which is not in this trade.
    const outcome = await trade(
      tradeState({ aOut: [101], bOut: [112], minutes: [{ playerId: 133, minutes: 60 }] }),
    );
    expectProblem(outcome, { kind: "minutes_player", playerId: 133, minutes: 60 });
  });

  it("ignores a hand-set minute inside 0 to 48 for a player on neither side", async () => {
    const outcome = await trade(
      tradeState({ aOut: [101], bOut: [112], minutes: [{ playerId: 133, minutes: 30 }] }),
    );
    expect(outcome.ok).toBe(true);
  });

  it("names a minute fault before a roster that is too small", async () => {
    // Team 1 sends all 11 players out and gets 112 back: too few players, but 60 minutes come first.
    const all = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111];
    const outcome = await trade(
      tradeState({ aOut: all, bOut: [112], minutes: [{ playerId: 112, minutes: 60 }] }),
    );
    expectProblem(outcome, { kind: "minutes_player", playerId: 112, minutes: 60, side: "a" });
  });

  it("names a team left with too few players, on its side", async () => {
    // Team a sends all 11 players out and gets only 112 back: one player, so too few.
    const all = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111];
    expectProblem(await trade(tradeState({ aOut: all, bOut: [112] })), {
      kind: "too_few_players",
      count: 1,
      side: "a",
    });
  });

  it("names an unknown team as a team with too few players, on its side", async () => {
    // Team 999 is not in teams.json, so its roster is empty; 101 leaves team a and joins it.
    expectProblem(await trade(tradeState({ b: 999, aOut: [101] })), {
      kind: "too_few_players",
      count: 1,
      side: "b",
    });
  });

  it("gives the answer that the lib/state and lib/model calls give, side for side", async () => {
    const { data, state, pair, table } = await tradeFixture(tradeState({ aOut: [101], bOut: [112] }));
    const outcome = valueOf(await createGamesEngine(data, unusedRun).trade(state, new AbortController().signal));
    const afterA = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "a");
    const afterB = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "b");
    expect(outcome.a.before).toEqual(projectTeam(pair.first, table, LEAGUE));
    expect(outcome.a.after).toEqual(projectTeam(afterA, table, LEAGUE));
    expect(outcome.a.change).toEqual(changeBetween(pair.first, afterA, table, LEAGUE));
    expect(outcome.b.before).toEqual(projectTeam(pair.second, table, LEAGUE));
    expect(outcome.b.after).toEqual(projectTeam(afterB, table, LEAGUE));
    expect(outcome.b.change).toEqual(changeBetween(pair.second, afterB, table, LEAGUE));
    expect(outcome.a.tiers).toEqual(META.provenance.projection.tiers);
    expect(outcome.b.tiers).toEqual(META.provenance.projection.tiers);
  });

  it("works a three-for-one trade out to a total of 240 for the team that receives", async () => {
    const { data, state, pair, table } = await tradeFixture(
      tradeState({ aOut: [101, 102, 103], bOut: [112] }),
    );
    const outcome = valueOf(await createGamesEngine(data, unusedRun).trade(state, new AbortController().signal));
    const afterA = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "a");
    expect(afterA).toHaveLength(9);
    expect(afterA.reduce((sum, slot) => sum + slot.minutes, 0)).toBeCloseTo(240, 9);
    expect(outcome.a.after).toEqual(projectTeam(afterA, table, LEAGUE));
  });

  it("gives the unrated players of each side, incoming last, and no others", async () => {
    // 108 is on team 1 without a rating and 119 is on team 2 without one. Each side gets the
    // other's unrated player only when he joins: 119 joins team 1 and is unrated, so he comes last.
    const outcome = valueOf(
      await trade(tradeState({ aOut: [108, 101], bOut: [119, 112] })),
    );
    expect(outcome.a.unrated).toEqual([108, 119]);
    expect(outcome.b.unrated).toEqual([119, 108]);
  });

  it("treats a trade and its mirror as the same trade from either side", async () => {
    // trade(1, 2, [101], [112]) and trade(2, 1, [112], [101]) describe one trade, so each team
    // has the same before, after and change on whichever side it is.
    const forward = valueOf(await trade(tradeState({ a: 1, b: 2, aOut: [101], bOut: [112] })));
    const mirror = valueOf(await trade(tradeState({ a: 2, b: 1, aOut: [112], bOut: [101] })));
    expect(mirror.b).toEqual(forward.a);
    expect(mirror.a).toEqual(forward.b);
  });

  it("names a literal trade back from the base rosters as an unknown player", async () => {
    // Team 1 received 112, so a trade back would send 112 from team 1, which no longer has him.
    expectProblem(await trade(tradeState({ a: 1, b: 2, aOut: [112], bOut: [101] })), {
      kind: "unknown_player",
      playerId: 112,
    });
  });

  it("is refused at once after an abort, without loading anything", async () => {
    const controller = new AbortController();
    controller.abort();
    const engine = createGamesEngine(fixtureData(), unusedRun);
    await expect(engine.trade(tradeState({ aOut: [101] }), controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
  });

  it("rejects with an AbortError while the files are still loading, and never answers", async () => {
    const controller = new AbortController();
    const engine = createGamesEngine(fixtureData({ gate: new Promise<void>(() => undefined) }), unusedRun);
    const pending = engine.trade(tradeState({ aOut: [101] }), controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
  });
});

/** The pair's rosters and the table, for the direct calls of the trade tests. */
async function tradeFixture(state: TradeState): Promise<{
  data: DataLoaders;
  state: TradeState;
  pair: ReturnType<typeof pairRosters>;
  table: RatingTable;
}> {
  const data = fixtureData();
  const pair = pairRosters(TEAMS, PLAYERS.players, state.a ?? 0, state.b ?? 0);
  return { data, state, pair, table: await directTable(data) };
}
