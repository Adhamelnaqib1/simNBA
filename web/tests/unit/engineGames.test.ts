/**
 * The engine's trade and simulator answers, over the real loaders and the fixture files (through a
 * fake network). Each answer is checked against direct calls of the lib/model and lib/state
 * functions, and the numbers that matter are worked out by hand in the comments.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

import { createGamesEngine } from "@/lib/engine/games";
import {
  DATA_BASE,
  type DataIo,
  type DataLoaders,
  type Draws,
  createDataLoaders,
} from "@/lib/data/load";
import type {
  League,
  Meta,
  PlayersFile,
  SimFile,
  Slot,
  Tier,
  TeamsFile,
  UnitsFile,
} from "@/lib/data/types";
import { type RatingTable, changeBetween, projectTeam } from "@/lib/model/project";
import type { Outcome, Problem, Ratings, SimAnswer, TradeAnswer } from "@/lib/results/types";
import type { SimInput } from "@/lib/model/simulate";
import { runSimulation } from "@/lib/model/simulateRun";
import type { SimOutput } from "@/lib/model/simulateClient";
import { pairRosters } from "@/lib/state/pairRosters";
import { totalMinutes } from "@/lib/state/minutes";
import { minutesAfterTrade } from "@/lib/state/tradeMinutes";
import type { SideState, SimState, TradeState } from "@/lib/state/url";

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));
/** A folder of the real site export, when one is given. */
const REAL_DIR = process.env.SIMNBA_SITE_DATA;

/** Options of the fake network: replaced files, a gate every request waits for. */
interface FixtureOptions {
  readonly dir?: string;
  /** Receives the name of every file asked for, in order. */
  readonly requests?: string[];
  readonly files?: Readonly<Record<string, unknown>>;
  readonly gate?: Promise<void>;
}

/** Loaders over the fixture files, with the requests they make recorded. */
function fixtureData(options: FixtureOptions = {}): DataLoaders {
  const io: DataIo = {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      options.requests?.push(file);
      if (options.gate !== undefined) await options.gate;
      const replaced = options.files?.[file];
      if (replaced !== undefined) {
        return new Response(JSON.stringify(replaced), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      const path = `${options.dir ?? FIXTURE_DIR}${file}`;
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
const SIM = fixtureJson<SimFile>("sim.json");
const UNITS = fixtureJson<UnitsFile>("units.json");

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

/** The fixture meta with other tiers for the projection and the simulator. */
function metaWithTiers(projection: Tier[], simulator: Tier[]): Meta {
  const meta: Meta = structuredClone(META);
  meta.provenance.projection.tiers = projection;
  meta.provenance.simulator.tiers = simulator;
  return meta;
}

describe("the trade answer", () => {
  it("is incomplete while a team is not chosen", async () => {
    expectProblem(await trade(tradeState({ a: null, aOut: [101] })), { kind: "incomplete" });
    expectProblem(await trade(tradeState({ b: null, aOut: [101] })), { kind: "incomplete" });
  });

  it("is incomplete while nobody moves", async () => {
    expectProblem(await trade(tradeState({})), { kind: "incomplete" });
  });

  it("is incomplete for a trade of a team with itself", async () => {
    expectProblem(await trade(tradeState({ b: 1, aOut: [101] })), { kind: "incomplete" });
  });

  it("names a player listed twice before a player who is not on the roster", async () => {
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

  it("names a player who is not on the roster of the team the player leaves", async () => {
    expectProblem(await trade(tradeState({ aOut: [112] })), { kind: "unknown_player", playerId: 112 });
    expectProblem(await trade(tradeState({ bOut: [101] })), { kind: "unknown_player", playerId: 101 });
  });

  it("names a player who played for both teams only with the team the player played for last", async () => {
    // Player 107 is on teams 1 and 3; the last team is 3, so team 1 does not have that player to trade.
    expectProblem(await trade(tradeState({ a: 1, b: 3, aOut: [107] })), {
      kind: "unknown_player",
      playerId: 107,
    });
  });

  it("names a hand-set minute over 48 for the side the player ends on", async () => {
    // 112 leaves team b and joins team a, so the player ends on side a; 50 minutes are outside 0 to 48.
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

  it("names an unknown team as a team with no players, before the trade is worked out", async () => {
    // Team 999 is not in teams.json, so its roster is empty before the trade.
    expectProblem(await trade(tradeState({ b: 999, aOut: [101] })), {
      kind: "too_few_players",
      count: 0,
      side: "b",
    });
  });

  it("names an unknown team that would receive five players, and does not throw", async () => {
    expectProblem(await trade(tradeState({ b: 999, aOut: [101, 102, 103, 104, 105] })), {
      kind: "too_few_players",
      count: 0,
      side: "b",
    });
  });

  it("names an unknown team a that would receive five players, and does not throw", async () => {
    expectProblem(await trade(tradeState({ a: 999, bOut: [112, 113, 114, 115, 116] })), {
      kind: "too_few_players",
      count: 0,
      side: "a",
    });
  });

  it("names a trade whose team a totals 232 after the trade, not 240", async () => {
    // Teams 1 and 2 have five players at 48 minutes each. Team 1 loses 101 and takes 112 (48
    // minutes), and 102 is cut to 40, so 40 + 48 * 3 + 48 = 232 and the total is named for a.
    const files = { "teams.json": teamsWithFiveAt48(TEAMS, [1, 2]) };
    expectProblem(
      await trade(
        tradeState({
          aOut: [101],
          bOut: [112],
          minutes: [
            { playerId: 102, minutes: 40 },
            { playerId: 113, minutes: 30 },
          ],
        }),
        { files },
      ),
      { kind: "minutes_total", total: 232, side: "a" },
    );
  });

  it("accepts a hand-set minute of exactly 0", async () => {
    const outcome = await trade(
      tradeState({ aOut: [101], bOut: [112], minutes: [{ playerId: 102, minutes: 0 }] }),
    );
    expect(outcome.ok).toBe(true);
  });

  it("accepts a hand-set minute of exactly 48", async () => {
    const outcome = await trade(
      tradeState({ aOut: [101], bOut: [112], minutes: [{ playerId: 102, minutes: 48 }] }),
    );
    expect(outcome.ok).toBe(true);
  });

  it("gives the trade's tiers from the projection entry of meta.json, and box scores for the newest season", async () => {
    // A trade is on the rosters of teams.json's season, which is the newest, so its minutes are box scores.
    const answer = valueOf(
      await trade(tradeState({ aOut: [101], bOut: [112] }), {
        files: { "meta.json": metaWithTiers(["pbp"], ["box"]) },
      }),
    );
    expect(answer.a.tiers).toEqual(["pbp", "box"]);
    expect(answer.b.tiers).toEqual(["pbp", "box"]);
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
    expect(outcome.a.tiers).toEqual([...META.provenance.projection.tiers, "box"]);
    expect(outcome.b.tiers).toEqual([...META.provenance.projection.tiers, "box"]);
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
    // other's unrated player only when the player joins: 119 joins team 1 and is unrated, so 119 comes last.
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
    // Team 1 received 112, so a trade back would send 112 from team 1, which no longer has that player.
    expectProblem(await trade(tradeState({ a: 1, b: 2, aOut: [112], bOut: [101] })), {
      kind: "unknown_player",
      playerId: 112,
    });
  });

  it("is refused at once after an abort, without loading anything", async () => {
    const controller = new AbortController();
    controller.abort();
    const requests: string[] = [];
    const engine = createGamesEngine(fixtureData({ requests }), unusedRun);
    await expect(engine.trade(tradeState({ aOut: [101] }), controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
    expect(requests).toEqual([]);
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

/** The full roster of a team in teams.json, as the page sends it. */
function rosterOf(teamId: number): Slot[] {
  return (TEAMS.teams.find((team) => team.id === teamId)?.roster ?? []).map((slot) => ({ ...slot }));
}

function sideOf(teamId: number | null, slots: Slot[] = []): SideState {
  return { team: teamId, season: null, slots };
}

function simState(overrides: Partial<SimState> = {}): SimState {
  return { home: sideOf(1, rosterOf(1)), away: sideOf(2, rosterOf(2)), seed: 42, ...overrides };
}

/** The simulator run for real, as the worker runs it, with the input it was given recorded. */
function recordingRun(seen: SimInput[]): (input: SimInput) => Promise<SimOutput> {
  return (input) => {
    seen.push(input);
    const reply = runSimulation({ input });
    return "error" in reply ? Promise.reject(new Error(reply.error)) : Promise.resolve(reply.answer);
  };
}

/** Runs the simulator question on the fixture files, with the real simulator behind it. */
async function simulate(
  state: SimState,
  options: FixtureOptions = {},
): Promise<Outcome<SimAnswer>> {
  const engine = createGamesEngine(fixtureData(options), recordingRun([]));
  return engine.simulate(state, new AbortController().signal);
}

describe("the simulator answer", () => {
  it("is incomplete while a side has neither a team nor players", async () => {
    expectProblem(await simulate(simState({ home: sideOf(null) })), { kind: "incomplete" });
    expectProblem(await simulate(simState({ away: sideOf(null) })), { kind: "incomplete" });
  });

  it("names a minutes fault on the home side", async () => {
    const home = rosterOf(1);
    const first = home[0];
    if (first === undefined) throw new Error("the fixture roster is empty");
    first.minutes = 60;
    expectProblem(await simulate(simState({ home: sideOf(1, home) })), {
      kind: "minutes_player",
      playerId: first.playerId,
      minutes: 60,
      side: "home",
    });
  });

  it("names too few players on the away side", async () => {
    const away = rosterOf(2).slice(0, 4);
    expectProblem(await simulate(simState({ away: sideOf(2, away) })), {
      kind: "too_few_players",
      count: 4,
      side: "away",
    });
  });

  it("names the home side's fault before the away side's", async () => {
    const home = rosterOf(1).slice(0, 4);
    const away = rosterOf(2).slice(0, 4);
    expectProblem(await simulate(simState({ home: sideOf(1, home), away: sideOf(2, away) })), {
      kind: "too_few_players",
      count: 4,
      side: "home",
    });
  });

  it("runs a player who is on both sides, and keeps him on each side", async () => {
    // Team 1 with 111 replaced by 112, who also plays for team 2 in the same season: both sides
    // keep him, and each side's games use its own minutes.
    const home = rosterOf(1).map((slot) => (slot.playerId === 111 ? { ...slot, playerId: 112 } : slot));
    const seen: SimInput[] = [];
    const answer = valueOf(
      await createGamesEngine(fixtureData(), recordingRun(seen)).simulate(
        simState({ home: sideOf(1, home) }),
        new AbortController().signal,
      ),
    );
    expect(Number.isFinite(answer.margin.point)).toBe(true);
    expect(seen[0]?.home.slots.some((slot) => slot.playerId === 112)).toBe(true);
    expect(seen[0]?.away.slots.some((slot) => slot.playerId === 112)).toBe(true);
  });

  it("names an unknown player on a side", async () => {
    const away = [...rosterOf(2).slice(0, 10), { playerId: 9999, minutes: 0 }];
    expectProblem(await simulate(simState({ away: sideOf(2, away) })), {
      kind: "unknown_player",
      playerId: 9999,
    });
  });

  it("gives a side with no base team league pace and no real units", async () => {
    const seen: SimInput[] = [];
    const engine = createGamesEngine(fixtureData(), recordingRun(seen));
    const state = simState({ home: sideOf(null, rosterOf(1)) });
    valueOf(await engine.simulate(state, new AbortController().signal));
    expect(seen[0]?.home.pace).toBe(LEAGUE.pace);
    expect(seen[0]?.home.units).toBeNull();
  });

  it("gives a team id that is not in teams.json league pace and no real units", async () => {
    const seen: SimInput[] = [];
    const engine = createGamesEngine(fixtureData(), recordingRun(seen));
    valueOf(await engine.simulate(simState({ home: sideOf(999, rosterOf(1)) }), new AbortController().signal));
    expect(seen[0]?.home.pace).toBe(LEAGUE.pace);
    expect(seen[0]?.home.units).toBeNull();
  });
});

describe("the simulator input", () => {
  it("is the team, league, sim, usage and seed files, field by field", async () => {
    const seen: SimInput[] = [];
    const data = fixtureData();
    const answer = await createGamesEngine(data, recordingRun(seen)).simulate(
      simState({ seed: 42 }),
      new AbortController().signal,
    );
    valueOf(answer);
    const input = seen[0];
    if (input === undefined) throw new Error("the simulator was not run");
    const draws = await data.loadDraws();
    const players = await data.loadPlayers();
    expect(input.home.pace).toBe(TEAMS.teams[0]?.pace);
    expect(input.away.pace).toBe(TEAMS.teams[1]?.pace);
    expect(input.home.units).toEqual(unitsOf(1));
    expect(input.away.units).toEqual(unitsOf(2));
    expect(input.league).toEqual({ level: LEAGUE.level, home: LEAGUE.home });
    expect(input.sim).toEqual(SIM);
    expect(input.curve).toEqual(LEAGUE.usage);
    expect(input.seed).toBe(42);
    expect(input.games).toBeUndefined();
    expect(input.ratings.o).toEqual(draws.offence);
    expect(input.ratings.d).toEqual(draws.defence);
    // Player 101 is column 0; unrated 108 has no column, so the simulator counts that player as 0.
    expect(input.ratings.column.get(101)).toBe(0);
    expect(input.ratings.column.has(108)).toBe(false);
    const player101 = players.players.find((player) => player.id === 101);
    expect(input.usage.get(101)).toEqual({ usg: player101?.usg, shot: player101?.shot });
  });

  it("gives real units to an unedited team and null to a team whose minutes changed", async () => {
    const seen: SimInput[] = [];
    const home = rosterOf(1);
    const first = home[0];
    const second = home[1];
    if (first === undefined || second === undefined) throw new Error("fixture roster too short");
    first.minutes += 0.1;
    second.minutes -= 0.1;
    await createGamesEngine(fixtureData(), recordingRun(seen)).simulate(
      simState({ home: sideOf(1, home) }),
      new AbortController().signal,
    );
    expect(seen[0]?.home.units).toBeNull();
    expect(seen[0]?.away.units).toEqual(unitsOf(2));
  });

  it("keeps real units for a roster whose minutes differ by less than a tenth", async () => {
    const seen: SimInput[] = [];
    const home = rosterOf(1);
    // Moves of a hundredth keep the total at 240, and a hundredth is less than half a tenth.
    const first = home[0];
    const second = home[1];
    if (first === undefined || second === undefined) throw new Error("fixture roster too short");
    first.minutes += 0.01;
    second.minutes -= 0.01;
    await createGamesEngine(fixtureData(), recordingRun(seen)).simulate(
      simState({ home: sideOf(1, home) }),
      new AbortController().signal,
    );
    expect(seen[0]?.home.units).toEqual(unitsOf(1));
  });

  it("gives null units to a team that has no entry in units.json", async () => {
    const seen: SimInput[] = [];
    const units = { ...UNITS, teams: UNITS.teams.filter((team) => team.teamId !== 1) };
    await createGamesEngine(fixtureData({ files: { "units.json": units } }), recordingRun(seen)).simulate(
      simState(),
      new AbortController().signal,
    );
    expect(seen[0]?.home.units).toBeNull();
    expect(seen[0]?.away.units).toEqual(unitsOf(2));
  });

  it("names the lineups as sampled when the held-out check says sampled is as good", async () => {
    // The fixture's check says sampled_ok: real units are not used for unedited teams.
    const answer = valueOf(await simulate(simState()));
    expect(answer.lineups).toEqual({ home: "sampled", away: "sampled" });
  });

  it("names the lineups as real when the held-out check says sampled is worse", async () => {
    const sim = { ...SIM, lineupCheck: { ...SIM.lineupCheck, verdict: "sampled_worse" as const } };
    const answer = valueOf(await simulate(simState(), { files: { "sim.json": sim } }));
    expect(answer.lineups).toEqual({ home: "real", away: "real" });
  });

  it("names the players with no rating as unrated, home side first", async () => {
    // 108 (home, team 1) and 119 (away, team 2) have no rating and play minutes.
    const answer = valueOf(await simulate(simState()));
    expect(answer.unrated).toEqual([108, 119]);
    expect(answer.tiers).toEqual(META.provenance.simulator.tiers);
  });

  it("gives the team's pace to a side with a base team", async () => {
    const seen: SimInput[] = [];
    // Team 3 shares 107 with team 1, so the home side here is team 2.
    await createGamesEngine(fixtureData(), recordingRun(seen)).simulate(
      simState({ home: sideOf(2, rosterOf(2)), away: sideOf(3, rosterOf(3)) }),
      new AbortController().signal,
    );
    expect(seen[0]?.away.pace).toBe(TEAMS.teams.find((team) => team.id === 3)?.pace);
  });
});

describe("the simulator's season files", () => {
  /** The 2012-13 roster of a team in its season file. */
  async function seasonRoster(season: string, teamId: number): Promise<Slot[]> {
    const file = await fixtureData().loadSeason(season);
    return (file.teams.find((team) => team.id === teamId)?.roster ?? []).map((slot) => ({ ...slot }));
  }

  it("takes a side's pace from the season file it is from", async () => {
    // The fixture's 2012-13 team 2 has its own pace in the file; this one is changed to show it.
    const file = JSON.parse(readFileSync(`${FIXTURE_DIR}seasons/2012-13.json`, "utf8")) as {
      teams: { id: number; pace: number }[];
    };
    for (const team of file.teams) if (team.id === 2) team.pace = 111.5;
    const seen: SimInput[] = [];
    const data = { files: { "seasons/2012-13.json": file } };
    await createGamesEngine(fixtureData(data), recordingRun(seen)).simulate(
      simState({
        home: { team: 2, season: "2012-13", slots: await seasonRoster("2012-13", 2) },
        away: sideOf(3, rosterOf(3)),
      }),
      new AbortController().signal,
    );
    expect(seen[0]?.home.pace).toBe(111.5);
    expect(seen[0]?.away.pace).toBe(TEAMS.teams.find((team) => team.id === 3)?.pace);
  });

  it("gives real units to an unedited 2025-26 team, and sampled lineups to an unedited 2012-13 team", async () => {
    const seen: SimInput[] = [];
    await createGamesEngine(fixtureData(), recordingRun(seen)).simulate(
      simState({
        home: { team: 1, season: "2012-13", slots: await seasonRoster("2012-13", 1) },
        away: { team: 2, season: "2025-26", slots: await seasonRoster("2025-26", 2) },
      }),
      new AbortController().signal,
    );
    expect(seen[0]?.home.units).toBeNull();
    expect(seen[0]?.away.units).toEqual(unitsOf(2));
  });

  it("gives a side with no season sampled fives from the newest season, and a 2025-26 side its real ones", async () => {
    // teams.json is the 2026-27 season here, which has no units: its side is sampled. The 2025-26
    // side is the units season, so it has its real units, and the held-out verdict decides use.
    const newest = { ...TEAMS, season: "2026-27" };
    const seen: SimInput[] = [];
    const engine = createGamesEngine(fixtureData({ files: { "teams.json": newest } }), recordingRun(seen));
    const answer = valueOf(
      await engine.simulate(
        simState({
          home: sideOf(1, rosterOf(1)),
          away: { team: 2, season: "2025-26", slots: await seasonRoster("2025-26", 2) },
        }),
        new AbortController().signal,
      ),
    );
    expect(seen[0]?.home.units).toBeNull();
    expect(seen[0]?.away.units).toEqual(unitsOf(2));
    expect(answer.lineups).toEqual({ home: "sampled", away: "sampled" });
  });

  it("uses the real units of the 2025-26 side when the held-out check says sampled is worse", async () => {
    const newest = { ...TEAMS, season: "2026-27" };
    const sim = { ...SIM, lineupCheck: { ...SIM.lineupCheck, verdict: "sampled_worse" as const } };
    const answer = valueOf(
      await simulate(
        simState({
          home: sideOf(1, rosterOf(1)),
          away: { team: 2, season: "2025-26", slots: await seasonRoster("2025-26", 2) },
        }),
        { files: { "teams.json": newest, "sim.json": sim } },
      ),
    );
    expect(answer.lineups).toEqual({ home: "sampled", away: "real" });
  });

  it("runs two sides of one franchise from different seasons, with the name's season kept", async () => {
    const seen: SimInput[] = [];
    const answer = valueOf(
      await createGamesEngine(fixtureData(), recordingRun(seen)).simulate(
        simState({
          home: { team: 1, season: "2012-13", slots: await seasonRoster("2012-13", 1) },
          away: { team: 1, season: "2025-26", slots: rosterOf(1) },
        }),
        new AbortController().signal,
      ),
    );
    expect(Number.isFinite(answer.margin.point)).toBe(true);
    expect(seen[0]?.home.slots.map((slot) => slot.playerId)).toEqual([101, 102, 103, 104, 105, 106, 108, 109, 110, 111]);
  });

  it("rejects a side whose season is not in the season data", async () => {
    const state = simState({ home: { team: 1, season: "1999-00", slots: rosterOf(1) } });
    await expect(simulate(state)).rejects.toThrow();
  });
});

/** The units.json entry of a team, as the simulator's side takes it. */
function unitsOf(teamId: number): SimInput["home"]["units"] {
  const entry = UNITS.teams.find((team) => team.teamId === teamId);
  return entry === undefined ? null : { o: entry.o, d: entry.d, players: entry.players };
}

describe("the simulator run", () => {
  it("gives the same answer for the same seed, and another answer for another seed", async () => {
    const first = valueOf(await simulate(simState({ seed: 42 })));
    const again = valueOf(await simulate(simState({ seed: 42 })));
    const other = valueOf(await simulate(simState({ seed: 7 })));
    expect(again).toEqual(first);
    expect(other.margin).not.toEqual(first.margin);
    expect(first.seed).toBe(42);
  });

  it("counts home court for the team that is at home when the sides are exchanged", async () => {
    // Home court adds league.home to the home side's points, so the two margins of one pair of
    // teams, one at home each way, add up to twice that, within simulation noise.
    const one = valueOf(await simulate(simState()));
    const exchanged = valueOf(
      await simulate(simState({ home: sideOf(2, rosterOf(2)), away: sideOf(1, rosterOf(1)) })),
    );
    expect(Math.abs(one.margin.point + exchanged.margin.point - 2 * LEAGUE.home)).toBeLessThan(1.5);
  });

  it("gives finite probabilities and margins", async () => {
    const answer = valueOf(await simulate(simState()));
    for (const value of [answer.homeWins.point, answer.homeWins.lo, answer.homeWins.hi]) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(1);
    }
    expect(Number.isFinite(answer.margin.point)).toBe(true);
  });
});

describe("the simulator abort", () => {
  it("rejects with an AbortError before anything is loaded, and asks for no file", async () => {
    const controller = new AbortController();
    controller.abort();
    const requests: string[] = [];
    const engine = createGamesEngine(fixtureData({ requests }), recordingRun([]));
    await expect(engine.simulate(simState(), controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
    expect(requests).toEqual([]);
  });

  it("rejects with an AbortError while the files are still loading", async () => {
    const controller = new AbortController();
    const engine = createGamesEngine(
      fixtureData({ gate: new Promise<void>(() => undefined) }),
      recordingRun([]),
    );
    const pending = engine.simulate(simState(), controller.signal);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
  });

  it("rejects with an AbortError while the simulator is running, and ends the run", async () => {
    const controller = new AbortController();
    let started: () => void = () => undefined;
    const runStarted = new Promise<void>((resolve) => {
      started = resolve;
    });
    const run = vi.fn((): Promise<SimOutput> => {
      started();
      return new Promise<SimOutput>(() => undefined);
    });
    const engine = createGamesEngine(fixtureData(), run);
    const pending = engine.simulate(simState(), controller.signal);
    await runStarted;
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    expect(run).toHaveBeenCalledTimes(1);
  });
});

/** Oklahoma City and Washington, by their NBA team ids. */
const OKLAHOMA_CITY = 1610612760;
const WASHINGTON = 1610612764;

/** Every estimate of a ratings set is a finite number. */
function expectFiniteRatings(ratings: Ratings): void {
  for (const estimate of [ratings.net, ratings.ortg, ratings.drtg]) {
    expect(Number.isFinite(estimate.point)).toBe(true);
    expect(Number.isFinite(estimate.lo)).toBe(true);
    expect(Number.isFinite(estimate.hi)).toBe(true);
  }
}

describe.skipIf(REAL_DIR === undefined)("the real export", () => {
  const data = (): DataLoaders => fixtureData({ dir: `${REAL_DIR}/` });

  it("checks the minutes of all 435 first-starter trades, and asks the engine for the shared and a ring", async () => {
    const loaders = data();
    const engine = createGamesEngine(loaders, unusedRun);
    const teams = await loaders.loadTeams();
    const players = (await loaders.loadPlayers()).players;
    // A ring of one pair per team (each with the next) covers every team without asking for all 435.
    const pairKey = (x: number, y: number): string => [x, y].sort((p, q) => p - q).join("-");
    const count = teams.teams.length;
    const ring = new Set(
      teams.teams.map((team, index) => pairKey(team.id, teams.teams[(index + 1) % count]?.id ?? 0)),
    );
    const covered = new Set<number>();
    let pairs = 0;
    for (const [index, first] of teams.teams.entries()) {
      for (const second of teams.teams.slice(index + 1)) {
        const pair = pairRosters(teams, players, first.id, second.id);
        const starterA = pair.first[0];
        const starterB = pair.second[0];
        if (starterA === undefined || starterB === undefined) throw new Error("a roster is empty");
        const state = tradeState({
          a: first.id,
          b: second.id,
          aOut: [starterA.playerId],
          bOut: [starterB.playerId],
        });
        const afterA = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "a");
        const afterB = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "b");
        expect(totalMinutes(afterA)).toBeCloseTo(240, 1);
        expect(totalMinutes(afterB)).toBeCloseTo(240, 1);
        pairs += 1;
        if (pair.shared.length === 0 && !ring.has(pairKey(first.id, second.id))) continue;
        const answer = valueOf(await engine.trade(state, new AbortController().signal));
        for (const side of [answer.a, answer.b]) {
          expectFiniteRatings(side.before);
          expectFiniteRatings(side.after);
          expectFiniteRatings(side.change);
        }
        covered.add(first.id).add(second.id);
      }
    }
    expect(pairs).toBe(435);
    expect(covered.size).toBe(teams.teams.length);
  }, 60_000);

  it("gives Oklahoma City more than half of its games at home against Washington", async () => {
    const loaders = data();
    const engine = createGamesEngine(loaders, recordingRun([]));
    const teams = await loaders.loadTeams();
    const roster = (id: number): SideState => sideOf(id, rosterFrom(teams, id));
    const started = performance.now();
    const answer = valueOf(
      await engine.simulate(
        { home: roster(OKLAHOMA_CITY), away: roster(WASHINGTON), seed: 42 },
        new AbortController().signal,
      ),
    );
    const seconds = (performance.now() - started) / 1000;
    console.info(`one simulator run (${answer.games} games): ${seconds.toFixed(2)} s`);
    expect(answer.homeWins.point).toBeGreaterThan(0.5);
    expect(Number.isFinite(answer.margin.point)).toBe(true);
  });

  it("names the lineups real or sampled as the held-out check says", async () => {
    const loaders = data();
    const engine = createGamesEngine(loaders, recordingRun([]));
    const teams = await loaders.loadTeams();
    const sim = await loaders.loadSim();
    const roster = (id: number): SideState => sideOf(id, rosterFrom(teams, id));
    const answer = valueOf(
      await engine.simulate(
        { home: roster(OKLAHOMA_CITY), away: roster(WASHINGTON), seed: 42 },
        new AbortController().signal,
      ),
    );
    const expected = sim.lineupCheck.verdict === "sampled_ok" ? "sampled" : "real";
    expect(answer.lineups).toEqual({ home: expected, away: expected });
  });
});

/** The full roster of a team in a loaded teams file. */
function rosterFrom(teams: TeamsFile, teamId: number): Slot[] {
  return (teams.teams.find((team) => team.id === teamId)?.roster ?? []).map((slot) => ({ ...slot }));
}

/** teams.json with the named teams cut to their first five players at 48 minutes each. */
function teamsWithFiveAt48(file: TeamsFile, teamIds: readonly number[]): TeamsFile {
  return {
    ...file,
    teams: file.teams.map((team) =>
      teamIds.includes(team.id)
        ? { ...team, roster: team.roster.slice(0, 5).map((slot) => ({ ...slot, minutes: 48 })) }
        : team,
    ),
  };
}

/** The home roster with its first player's minutes moved by `delta`. */
function homeShifted(delta: number): Slot[] {
  return rosterShifted(1, delta);
}

function awayShifted(delta: number): Slot[] {
  return rosterShifted(2, delta);
}

function rosterShifted(teamId: number, delta: number): Slot[] {
  const roster = rosterOf(teamId);
  const first = roster[0];
  if (first === undefined) throw new Error("the fixture roster is empty");
  first.minutes += delta;
  return roster;
}

describe("the simulator's exact total", () => {
  it("names a home total 0.04 off 240 as a minutes total on the home side", async () => {
    expect(await simulate(simState({ home: sideOf(1, homeShifted(0.04)) }))).toMatchObject({
      ok: false,
      problem: { kind: "minutes_total", side: "home", total: expect.closeTo(240.04, 9) },
    });
  });

  it("names an away total 0.04 off 240 as a minutes total on the away side", async () => {
    expect(await simulate(simState({ away: sideOf(2, awayShifted(0.04)) }))).toMatchObject({
      ok: false,
      problem: { kind: "minutes_total", side: "away", total: expect.closeTo(240.04, 9) },
    });
  });

  it("names a home total 0.001 off 240 the same way", async () => {
    expect(await simulate(simState({ home: sideOf(1, homeShifted(0.001)) }))).toMatchObject({
      ok: false,
      problem: { kind: "minutes_total", side: "home" },
    });
  });

  it("names a minutes_total a 5e-7 off 240, which the simulator's share limit cannot take", async () => {
    expect(await simulate(simState({ home: sideOf(1, homeShifted(5e-7)) }))).toMatchObject({
      ok: false,
      problem: { kind: "minutes_total", side: "home" },
    });
  });

  it("runs a roster of tenths that adds to 240.0 in floating point", async () => {
    const home = homeShifted(0.3);
    const second = home[1];
    if (second === undefined) throw new Error("the fixture roster is too short");
    second.minutes -= 0.3;
    expect((await simulate(simState({ home: sideOf(1, home) }))).ok).toBe(true);
  });
});

describe("the simulator's run and unrated list", () => {
  it("hands the run the signal of the question", async () => {
    const controller = new AbortController();
    const run = vi.fn((input: SimInput, signal: AbortSignal) => {
      void signal;
      return recordingRun([])(input);
    });
    await createGamesEngine(fixtureData(), run).simulate(simState(), controller.signal);
    expect(run.mock.calls[0]?.[1]).toBe(controller.signal);
  });

  it("gives the simulator's tiers from the simulator entry of meta.json", async () => {
    const answer = valueOf(
      await simulate(simState(), { files: { "meta.json": metaWithTiers(["pbp"], ["box"]) } }),
    );
    expect(answer.tiers).toEqual(["box"]);
  });

  it("does not name a player with no minutes as unrated", async () => {
    // Player 108 has no rating; the minutes move to 110 (9.23 to 27.69), so 108 plays none and is left out.
    const home = rosterOf(1);
    const unrated = home.find((slot) => slot.playerId === 108);
    const giver = home.find((slot) => slot.playerId === 110);
    if (unrated === undefined || giver === undefined) throw new Error("fixture roster is missing");
    giver.minutes += unrated.minutes;
    unrated.minutes = 0;
    const answer = valueOf(await simulate(simState({ home: sideOf(1, home) })));
    expect(answer.unrated).toEqual([119]);
  });
});
