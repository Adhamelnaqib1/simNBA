/**
 * The season model: the per-game chance and the season wins, against the Python run that wrote
 * web/tests/golden/season.json. The TypeScript run uses its own random numbers, so the season
 * numbers are compared within the Monte Carlo standard errors of both runs, not to the digit.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import seasonGolden from "../golden/season.json";
import { type DataIo, type DataLoaders, DATA_BASE, type Draws, createDataLoaders } from "@/lib/data/load";
import type { Meta, PlayersFile, SeasonFile, SeasonIndex, Slot } from "@/lib/data/types";
import { createSeasonEngine } from "@/lib/engine/season";
import { type SeasonInput, type SeasonOutput, gameWinChance, possessionCount, simulateSeason } from "@/lib/model/season";
import { type WorkerPort, runInWorker } from "@/lib/model/runInWorker";
import { runSeasonRequest } from "@/lib/model/seasonRun";
import type { Outcome, SeasonAnswer } from "@/lib/results/types";
import type { SeasonState } from "@/lib/state/url";

/** The golden league as the pure model takes it: nets flattened draw by draw. */
function goldenInput(overrides: Partial<SeasonInput> = {}): SeasonInput {
  const league = seasonGolden.league;
  const teams = league.pace.length;
  const net = new Float64Array(league.net.flat());
  return {
    net,
    teams,
    missSd: seasonGolden.missSd,
    pace: Float64Array.from(league.pace),
    schedule: Int32Array.from(league.schedule.flat()),
    hca: seasonGolden.hca,
    sigma: seasonGolden.sigma,
    sims: seasonGolden.sims,
    seed: seasonGolden.seed,
    conf: Uint8Array.from(league.conf),
    watch: 0,
    ...overrides,
  };
}

/** A small league: each row of nets is one rating draw, each entry one team; every pair meets at each home. */
function smallInput(nets: number[][], overrides: Partial<SeasonInput> = {}): SeasonInput {
  const teams = nets[0]?.length ?? 0;
  const games: number[] = [];
  for (let h = 0; h < teams; h += 1) {
    for (let a = 0; a < teams; a += 1) {
      if (h !== a) games.push(h, a);
    }
  }
  return {
    net: Float64Array.from(nets.flat()),
    teams,
    missSd: 0,
    pace: new Float64Array(teams).fill(100),
    schedule: Int32Array.from(games),
    hca: 0,
    sigma: 1,
    sims: 200,
    seed: 42,
    conf: new Uint8Array(teams),
    watch: 0,
    ...overrides,
  };
}

/** One team's wins over every season, read from the flat array. */
function column(wins: Int32Array, teams: number, team: number): number[] {
  const seasons = wins.length / teams;
  const values: number[] = [];
  for (let s = 0; s < seasons; s += 1) values.push(wins[s * teams + team] ?? NaN);
  return values;
}

function mean(values: readonly number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

/** Sample standard deviation of a list of wins. */
function sampleSd(values: readonly number[]): number {
  const m = mean(values);
  return Math.sqrt(values.reduce((acc, v) => acc + (v - m) ** 2, 0) / (values.length - 1));
}

/** Teams' wins in one season, read from the flat array. */
function seasonRow(wins: Int32Array, teams: number, season: number): number[] {
  return Array.from(wins.subarray(season * teams, (season + 1) * teams));
}

describe("the per-game win chance", () => {
  it("matches the Python model to 1e-9 for every golden case", () => {
    for (const game of seasonGolden.games) {
      const chance = gameWinChance(game.netHome, game.netAway, game.n, seasonGolden.hca, seasonGolden.sigma);
      expect(Math.abs(chance - game.expected)).toBeLessThan(1e-9);
    }
  });

  it("is one half for equal teams at no home court", () => {
    expect(gameWinChance(3, 3, 100, 0, 12)).toBeCloseTo(0.5, 15);
  });

  it("counts a possession rounded half up as Python's n_possessions does", () => {
    expect(possessionCount(99, 100)).toBe(100); // 99.5 rounds up
    expect(possessionCount(98.4, 100.5)).toBe(99); // 99.45 rounds down
    expect(possessionCount(100, 100)).toBe(100);
  });
});

/** Every check of one TypeScript run against the golden Python run, each failure named. */
function goldenMismatches(output: SeasonOutput, teams: number): string[] {
  const expected = seasonGolden.expected;
  const sims = seasonGolden.sims;
  const failures: string[] = [];
  for (let t = 0; t < teams; t += 1) {
    const values = column(output.wins, teams, t);
    const m = mean(values);
    const sd = sampleSd(values);
    const meanTol = 4 * Math.hypot(sd / Math.sqrt(sims), expected.meanSe[t] ?? NaN);
    if (!(Math.abs(m - (expected.mean[t] ?? NaN)) < meanTol)) failures.push(`mean of team ${t}`);
    const sdTol = 4 * Math.hypot(sd / Math.sqrt(2 * (sims - 1)), expected.sdSe[t] ?? NaN);
    if (!(Math.abs(sd - (expected.sd[t] ?? NaN)) < sdTol)) failures.push(`sd of team ${t}`);
    // A tail share is a binomial proportion from two independent runs: its standard error adds
    // the two runs' variances.
    const shareSe = (p: number): number => Math.sqrt(p * (1 - p) * (2 / sims));
    const lowP = expected.loShare[t] ?? NaN;
    const highP = expected.hiShare[t] ?? NaN;
    const low = values.filter((v) => v <= (expected.lo[t] ?? NaN)).length / sims;
    const high = values.filter((v) => v >= (expected.hi[t] ?? NaN)).length / sims;
    if (!(Math.abs(low - lowP) < 4 * shareSe(lowP))) failures.push(`low share of team ${t}`);
    if (!(Math.abs(high - highP) < 4 * shareSe(highP))) failures.push(`high share of team ${t}`);
  }
  return failures;
}

describe("the season simulation against the golden run", () => {
  it("matches the golden mean, sd and tail shares of every team within four standard errors", () => {
    const input = goldenInput();
    expect(goldenMismatches(simulateSeason(input), input.teams)).toEqual([]);
  });

  // Eight full runs take longer than the default five seconds on a busy machine.
  it("matches the golden run within four standard errors for eight other seeds too", { timeout: 30_000 }, () => {
    for (const seed of [7, 11, 13, 17, 19, 23, 29, 31]) {
      const input = goldenInput({ seed });
      expect(goldenMismatches(simulateSeason(input), input.teams), `seed ${seed}`).toEqual([]);
    }
  });
});

describe("the season simulation", () => {
  it("gives every season one win per game, so the wins of a season add up to its games", () => {
    const input = goldenInput({ sims: 500 });
    const result = simulateSeason(input);
    const games = input.schedule.length / 2;
    for (let s = 0; s < input.sims; s += 1) {
      const total = seasonRow(result.wins, input.teams, s).reduce((a, b) => a + b, 0);
      expect(total).toBe(games);
    }
  });

  it("gives the same wins and places for the same seed, and others for another seed", () => {
    const a = simulateSeason(goldenInput({ sims: 300 }));
    const b = simulateSeason(goldenInput({ sims: 300 }));
    expect(b.wins).toEqual(a.wins);
    expect(b.place).toEqual(a.place);
    const c = simulateSeason(goldenInput({ sims: 300, seed: 43 }));
    expect(c.wins).not.toEqual(a.wins);
  });

  it("draws one rating row for all teams in a season, so the seasons never split", () => {
    // Draw 0 has team 0 far ahead, draw 1 has team 1 far ahead, and the miss is zero. A season that
    // used one row for each team could split the games; one shared row cannot.
    const input = smallInput(
      [
        [100, -100],
        [-100, 100],
      ],
      { sims: 2000, sigma: 1 },
    );
    const result = simulateSeason(input);
    const shares = new Set<number>();
    for (let s = 0; s < input.sims; s += 1) {
      const won = result.wins[s * 2] ?? NaN;
      expect([0, 2]).toContain(won);
      shares.add(won);
    }
    expect(shares).toEqual(new Set([0, 2]));
  });

  it("gives a stronger team more wins on average", () => {
    // Team 0 is 5 points a game better than three teams at 0, with a real miss and game noise.
    const input = smallInput([[5, 0, 0, 0]], { sims: 800, missSd: 1, sigma: 12, hca: 2.6 });
    const result = simulateSeason(input);
    const means = [0, 1, 2, 3].map((t) => {
      let total = 0;
      for (let s = 0; s < input.sims; s += 1) total += result.wins[s * 4 + t] ?? 0;
      return total / input.sims;
    });
    expect(means[0] ?? NaN).toBeGreaterThan(Math.max(means[1] ?? NaN, means[2] ?? NaN, means[3] ?? NaN));
  });

  it("breaks conference ties at random with the seed, so a tied team takes each place about half the time", () => {
    // Two teams in one conference with equal ratings and no miss: they tie in wins in every season,
    // so the place of team 0 is 1 or 2, decided by the seeded tie-break.
    const input = smallInput(
      [
        [0, 0],
        [0, 0],
      ],
      { sims: 2000, sigma: 12, conf: new Uint8Array([0, 0]) },
    );
    const result = simulateSeason(input);
    const firsts = Array.from(result.place).filter((p) => p === 1).length;
    const seconds = Array.from(result.place).filter((p) => p === 2).length;
    expect(firsts + seconds).toBe(input.sims);
    // The standard error of a half over 2,000 seasons is about 0.011; four of them is 0.045.
    expect(Math.abs(firsts / input.sims - 0.5)).toBeLessThan(0.045);
    expect(simulateSeason(input).place).toEqual(result.place);
  });

  it("places a clearly strongest team first and a clearly weakest team last in its conference", () => {
    // Four teams in one conference, far apart in net and no miss: the order is never in doubt.
    const input = smallInput([[60, 20, -20, -60]], { sims: 300, sigma: 1 });
    const strongest = simulateSeason({ ...input, watch: 0 });
    const weakest = simulateSeason({ ...input, watch: 3 });
    expect(Array.from(strongest.place).every((p) => p === 1)).toBe(true);
    expect(Array.from(weakest.place).every((p) => p === 4)).toBe(true);
  });

  it("does not let a team in the other conference change its place", () => {
    const input = smallInput(
      [
        [0, 0, 50],
        [0, 0, 50],
      ],
      { sims: 300, conf: new Uint8Array([0, 0, 1]), sigma: 1 },
    );
    const result = simulateSeason(input);
    expect(Array.from(result.place).every((p) => p === 1 || p === 2)).toBe(true);
  });
});

describe("the season refusals", () => {
  it("refuses a net list that does not hold a whole number of teams in each draw", () => {
    expect(() => simulateSeason(smallInput([[1, 2, 3]], { teams: 2 }))).toThrow(RangeError);
  });

  it("refuses a game between a team and itself", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { schedule: Int32Array.from([1, 1]) }))).toThrow(
      RangeError,
    );
  });

  it("refuses a game position outside the teams", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { schedule: Int32Array.from([0, 2]) }))).toThrow(
      RangeError,
    );
  });

  it("refuses a non-finite rating", () => {
    expect(() => simulateSeason(smallInput([[0, Number.NaN]]))).toThrow(RangeError);
  });

  it("refuses a sigma that is not positive", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { sigma: 0 }))).toThrow(RangeError);
  });

  it("refuses a run of zero seasons", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { sims: 0 }))).toThrow(RangeError);
  });

  it("refuses a conference that is not 0 or 1", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { conf: new Uint8Array([0, 2]) }))).toThrow(
      RangeError,
    );
  });

  it("refuses a watched team outside the teams", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { watch: 2 }))).toThrow(RangeError);
  });

  it("refuses a seed outside the 32-bit range", () => {
    expect(() => simulateSeason(smallInput([[0, 0]], { seed: 2 ** 32 }))).toThrow(RangeError);
  });
});

/** A worker stand-in that records what the client sent and how often it was ended. */
class FakePort implements WorkerPort {
  posted: unknown[] = [];
  terminations = 0;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: ((event: MessageEvent) => void) | null = null;

  postMessage(message: unknown): void {
    this.posted.push(message);
  }

  terminate(): void {
    this.terminations += 1;
  }
}

describe("the season worker's run and client", () => {
  it("answers a valid request with the wins and places of the model", () => {
    const input = smallInput([[0, 0]], { sims: 50 });
    const reply = runSeasonRequest({ input });
    expect(reply).toEqual({ answer: simulateSeason(input) });
  });

  it("answers an invalid request with the error text, and does not throw", () => {
    const reply = runSeasonRequest({ input: smallInput([[0, 0]], { sims: 0 }) });
    expect(reply).toEqual({ error: "sims must be at least 1, got 0" });
  });

  it("resolves with the worker's answer and ends the worker", async () => {
    const port = new FakePort();
    const input = smallInput([[0, 0]], { sims: 5 });
    const run = runInWorker<SeasonInput, SeasonOutput>(() => port, input, new AbortController().signal);
    expect(port.posted).toEqual([{ input }]);
    port.onmessage?.({ data: { answer: { wins: new Int32Array(10), place: new Uint8Array(5) } } } as MessageEvent);
    await expect(run).resolves.toMatchObject({ wins: expect.any(Int32Array) });
    expect(port.terminations).toBe(1);
  });

  it("rejects with the worker's error text and ends the worker", async () => {
    const port = new FakePort();
    const run = runInWorker<SeasonInput, SeasonOutput>(() => port, smallInput([[0, 0]]), new AbortController().signal);
    port.onmessage?.({ data: { error: "sigma must be positive" } } as MessageEvent);
    await expect(run).rejects.toThrow("sigma must be positive");
    expect(port.terminations).toBe(1);
  });

  it("ends the worker and rejects with an AbortError when the signal aborts mid-run", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const run = runInWorker<SeasonInput, SeasonOutput>(() => port, smallInput([[0, 0]]), controller.signal);
    controller.abort();
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    expect(port.terminations).toBe(1);
  });

  it("makes no worker for a signal that has already aborted", async () => {
    let made = 0;
    const controller = new AbortController();
    controller.abort();
    const run = runInWorker<SeasonInput, SeasonOutput>(
      () => {
        made += 1;
        return new FakePort();
      },
      smallInput([[0, 0]]),
      controller.signal,
    );
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    expect(made).toBe(0);
  });
});

// ---------------------------------------------------------------- the engine's season answer

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));

/** Loaders over the fixture files, through a fake network, as engineGames.test.ts does. */
function fixtureData(requests: string[] = [], replaced: Readonly<Record<string, unknown>> = {}): DataLoaders {
  const io: DataIo = {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      requests.push(file);
      const body = replaced[file];
      if (body !== undefined) {
        return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
      }
      const path = `${FIXTURE_DIR}${file}`;
      if (!existsSync(path)) return new Response(null, { status: 404 });
      return new Response(new Uint8Array(readFileSync(path)), { status: 200 });
    },
  };
  return createDataLoaders(io);
}

function fixtureJson<T>(file: string): T {
  return JSON.parse(readFileSync(`${FIXTURE_DIR}${file}`, "utf8")) as T;
}

const SEASON_2012 = fixtureJson<SeasonFile>("seasons/2012-13.json");
const SEASON_2025 = fixtureJson<SeasonFile>("seasons/2025-26.json");
const SEASON_INDEX = fixtureJson<SeasonIndex>("seasons/index.json");
const FIXTURE_META = fixtureJson<Meta>("meta.json");
const FIXTURE_PLAYERS = fixtureJson<PlayersFile>("players.json");

/** The fixture 2012-13 team 1 as a built team: its own roster, pace and season. */
function builtState(overrides: Partial<SeasonState> = {}): SeasonState {
  const team = SEASON_2012.teams.find((entry) => entry.id === 1);
  return {
    team: 1,
    season: "2012-13",
    slots: (team?.roster ?? []).map((slot) => ({ ...slot })),
    floor: [],
    in: "2025-26",
    replaces: 2,
    seed: 42,
    ...overrides,
  };
}

/** The pure model, as the worker runs it, for the engine's tests. */
const inline = (input: SeasonInput): Promise<SeasonOutput> => Promise.resolve(simulateSeason(input));

async function seasonOutcome(
  state: SeasonState,
  requests: string[] = [],
  replaced: Readonly<Record<string, unknown>> = {},
): Promise<Outcome<SeasonAnswer>> {
  return createSeasonEngine(fixtureData(requests, replaced), inline).season(state, new AbortController().signal);
}

function answerOf(outcome: Outcome<SeasonAnswer>): SeasonAnswer {
  if (!outcome.ok) throw new Error(`expected an answer, got ${JSON.stringify(outcome.problem)}`);
  return outcome.value;
}

/** Each rated player's column in the fixture draws, and the draws themselves. */
async function ratingsOf(): Promise<{ draws: Draws; column: Map<number, number> }> {
  const data = fixtureData();
  const draws = await data.loadDraws();
  const column = new Map<number, number>();
  for (const player of FIXTURE_PLAYERS.players) if (player.draw !== null) column.set(player.id, player.draw);
  return { draws, column };
}

/**
 * The net rating of a roster in every draw, written out from the model's definition: for each
 * draw, the sum of minutes over 48 times offence plus defence, unrated players at 0.
 */
function netRowOf(slots: readonly Slot[], ratings: { draws: Draws; column: Map<number, number> }): Float64Array {
  const { draws, column } = ratings;
  const net = new Float64Array(draws.draws);
  for (const slot of slots) {
    const col = column.get(slot.playerId);
    if (col === undefined) continue;
    const share = slot.minutes / 48;
    for (let b = 0; b < draws.draws; b += 1) {
      net[b] = (net[b] ?? 0) + share * ((draws.offence[col]?.[b] ?? 0) + (draws.defence[col]?.[b] ?? 0));
    }
  }
  return net;
}

/**
 * The mean wins of every team, worked out by the pure model straight from the fixture files: the
 * replaced team's row is the built roster's, its pace the built team's, its games the replaced
 * team's. The engine's answer must give these means exactly.
 */
async function referenceMeans(state: SeasonState): Promise<{ means: number[]; watch: number }> {
  const ratings = await ratingsOf();
  const played = state.in === "2025-26" ? SEASON_2025 : SEASON_2012;
  const built = state.season === "2012-13" ? SEASON_2012 : SEASON_2025;
  const teams = played.teams.length;
  const watch = played.teams.findIndex((team) => team.id === state.replaces);
  const net = new Float64Array(ratings.draws.draws * teams);
  const pace = new Float64Array(teams);
  played.teams.forEach((team, t) => {
    const roster = t === watch ? state.slots : team.roster;
    const row = netRowOf(roster, ratings);
    for (let b = 0; b < row.length; b += 1) net[b * teams + t] = row[b] ?? 0;
    pace[t] = t === watch ? (built.teams.find((entry) => entry.id === state.team)?.pace ?? 0) : team.pace;
  });
  const output = simulateSeason({
    net,
    teams,
    missSd: SEASON_INDEX.model.missSd,
    pace,
    schedule: Int32Array.from(played.games.flat()),
    hca: SEASON_INDEX.model.hca,
    sigma: SEASON_INDEX.model.sigma,
    sims: SEASON_INDEX.model.sims,
    seed: state.seed,
    conf: Uint8Array.from(played.teams.map((team) => (team.conf === "East" ? 0 : 1))),
    watch,
  });
  const means = played.teams.map((_, t) => {
    let total = 0;
    for (let s = 0; s < SEASON_INDEX.model.sims; s += 1) total += output.wins[s * teams + t] ?? 0;
    return total / SEASON_INDEX.model.sims;
  });
  return { means, watch };
}

describe("the season answer's refusals", () => {
  it("is incomplete while the built team, its season, the season to play or the team replaced is missing", async () => {
    for (const state of [
      builtState({ team: null }),
      builtState({ season: null }),
      builtState({ in: null }),
      builtState({ replaces: null }),
    ]) {
      expect(await seasonOutcome(state)).toEqual({ ok: false, problem: { kind: "incomplete" } });
    }
  });

  it("names a built team that is not in its season file, with its id", async () => {
    await expect(seasonOutcome(builtState({ team: 99 }))).rejects.toThrow(/99/);
  });

  it("names a replaced team that is not in the season it plays, with its id", async () => {
    await expect(seasonOutcome(builtState({ replaces: 99 }))).rejects.toThrow(/99/);
  });

  it("names an unknown player in the built roster", async () => {
    const slots = [...builtState().slots.slice(0, 9), { playerId: 9999, minutes: 8.73 }];
    expect(await seasonOutcome(builtState({ slots }))).toEqual({
      ok: false,
      problem: { kind: "unknown_player", playerId: 9999 },
    });
  });

  it("names a built roster with too few players", async () => {
    expect(await seasonOutcome(builtState({ slots: builtState().slots.slice(0, 4) }))).toEqual({
      ok: false,
      problem: { kind: "too_few_players", count: 4 },
    });
  });

  it("names a built roster whose minutes do not total 240", async () => {
    const slots = builtState().slots.map((slot, i) => (i === 0 ? { ...slot, minutes: slot.minutes - 8 } : slot));
    expect(await seasonOutcome(builtState({ slots }))).toEqual({
      ok: false,
      problem: { kind: "minutes_total", total: 232 },
    });
  });

  it("names a built roster with one player over 48 minutes", async () => {
    const slots = builtState().slots.map((slot, i) => (i === 0 ? { ...slot, minutes: 60 } : slot));
    expect(await seasonOutcome(builtState({ slots }))).toEqual({
      ok: false,
      problem: { kind: "minutes_player", playerId: 101, minutes: 60 },
    });
  });

  it("is refused at once after an abort, and asks for no file", async () => {
    const requests: string[] = [];
    const controller = new AbortController();
    controller.abort();
    const engine = createSeasonEngine(fixtureData(requests), inline);
    await expect(engine.season(builtState(), controller.signal)).rejects.toMatchObject({ name: "AbortError" });
    expect(requests).toEqual([]);
  });
});

describe("the season answer's summary, from hand-written wins", () => {
  // The built team is 2012-13 team 3 (West, pace 98.14), replacing 2025-26 team 2 (East, pace
  // 100.27). Its wins over the 2,000 seasons are 5 in 50 seasons, 7 in 1,900 and 9 in 50, so the
  // 2.5 and 97.5 percentiles are 6.95 and 7.05 and the mean is 7. Its place is 1 in 600 seasons,
  // 2 in 400, 8 in 200, 9 in 200 and 5 in 600. Other teams win 3, 2 and 4 in every season.
  const SIMS = 2000;
  const builtWins = (s: number): number => (s < 50 ? 5 : s >= 1950 ? 9 : 7);
  const builtPlace = (s: number): number => {
    if (s < 600) return 1;
    if (s < 1000) return 2;
    if (s < 1200) return 8;
    if (s < 1400) return 9;
    return 5;
  };
  const fixedWins = [3, 0, 2, 4];

  function handWritten(recorded: SeasonInput[]): (input: SeasonInput, signal: AbortSignal) => Promise<SeasonOutput> {
    return (input) => {
      recorded.push(input);
      const wins = new Int32Array(input.sims * input.teams);
      const place = new Uint8Array(input.sims);
      for (let s = 0; s < input.sims; s += 1) {
        for (let t = 0; t < input.teams; t += 1) {
          wins[s * input.teams + t] = t === input.watch ? builtWins(s) : (fixedWins[t] ?? 0);
        }
        place[s] = builtPlace(s);
      }
      return Promise.resolve({ wins, place });
    };
  }

  /** The built team's state: 2012-13 team 3, with unrated 132 playing and unrated 119 at 0 minutes. */
  function summaryState(): SeasonState {
    const team = SEASON_2012.teams.find((entry) => entry.id === 3);
    const slots = [...(team?.roster ?? []).map((slot) => ({ ...slot })), { playerId: 119, minutes: 0 }];
    return { team: 3, season: "2012-13", slots, floor: [], in: "2025-26", replaces: 2, seed: 5 };
  }

  async function summary(): Promise<{ answer: SeasonAnswer; recorded: SeasonInput[] }> {
    const recorded: SeasonInput[] = [];
    const engine = createSeasonEngine(fixtureData(), handWritten(recorded));
    const answer = answerOf(await engine.season(summaryState(), new AbortController().signal));
    return { answer, recorded };
  }

  it("gives the built team's exact mean, 2.5 and 97.5 percentiles and win counts", async () => {
    const { answer } = await summary();
    expect(answer.wins.point).toBeCloseTo(7, 12);
    expect(answer.wins.lo).toBeCloseTo(6.95, 9);
    expect(answer.wins.hi).toBeCloseTo(7.05, 9);
    expect(answer.winCounts).toEqual([
      { wins: 5, seasons: 50 },
      { wins: 7, seasons: 1900 },
      { wins: 9, seasons: 50 },
    ]);
    expect(answer.seasons).toBe(SIMS);
  });

  it("gives the built team's average place, and the shares first and in the top eight", async () => {
    const { answer } = await summary();
    // Mean of 600 ones, 400 twos, 200 eights, 200 nines and 600 fives over 2,000 seasons.
    expect(answer.place.average).toBeCloseTo(3.9, 12);
    expect(answer.place.first).toBeCloseTo(0.3, 12);
    // Places 1, 2, 5 and 8 make the top eight (1,800 seasons); 9 does not. A limit of 7 or 10 differs.
    expect(answer.place.topEight).toBeCloseTo(0.9, 12);
  });

  it("gives every team its own mean, the built row its replaced team's conference and record", async () => {
    const { answer } = await summary();
    expect(answer.table.map((row) => row.wins.point)).toEqual([3, 7, 2, 4]);
    expect(answer.table.map((row) => row.conf)).toEqual(["East", "East", "West", "West"]);
    const built = answer.table[1];
    expect(built).toMatchObject({ teamId: 3, built: true, conf: "East", record: { w: 2, l: 4 } });
    expect(answer.table.filter((row) => row.built)).toHaveLength(1);
  });

  it("names only the unrated players with minutes", async () => {
    const { answer } = await summary();
    expect(answer.unrated).toEqual([132]);
  });

  it("sends the model the replaced team's place, its conference and the built team's pace", async () => {
    const { recorded } = await summary();
    const input = recorded[0];
    if (input === undefined) throw new Error("the model was not run");
    expect(input.watch).toBe(1);
    expect(Array.from(input.conf)).toEqual([0, 0, 1, 1]);
    expect(Array.from(input.pace)).toEqual([99.81, 98.14, 98.14, 100.49]);
    expect(input.sims).toBe(SIMS);
    expect(input.seed).toBe(5);
  });
});

describe("the season answer", () => {
  it("gives every team the mean wins the pure model gives on the files, so the built team is the replaced row", async () => {
    const answer = answerOf(await seasonOutcome(builtState()));
    const reference = await referenceMeans(builtState());
    answer.table.forEach((row, t) => {
      expect(row.wins.point).toBeCloseTo(reference.means[t] ?? NaN, 9);
    });
  });

  it("has the mean wins of all teams add up to the games of the season", async () => {
    const answer = answerOf(await seasonOutcome(builtState()));
    const total = answer.table.reduce((sum, row) => sum + row.wins.point, 0);
    expect(total).toBeCloseTo(SEASON_2025.games.length, 9);
  });

  it("gives an identical built team the same means as the season file's own roster", async () => {
    // The built team is the team it replaces, rebuilt from the same file: nothing may change.
    const same = builtState({ team: 2, season: "2025-26", slots: SEASON_2025.teams[1]?.roster ?? [], replaces: 2 });
    const answer = answerOf(await seasonOutcome(same));
    const reference = await referenceMeans(same);
    expect(answer.table[reference.watch]?.wins.point ?? NaN).toBeCloseTo(reference.means[reference.watch] ?? NaN, 9);
  });

  it("gives the built team the replaced team's conference, record and a built flag, and no other row the flag", async () => {
    const answer = answerOf(await seasonOutcome(builtState()));
    const replaced = SEASON_2025.teams.find((team) => team.id === 2);
    const built = answer.table.filter((entry) => entry.built);
    expect(built).toEqual([
      expect.objectContaining({ teamId: 1, conf: replaced?.conf, record: replaced?.record }),
    ]);
  });

  it("counts the replaced team's games for the built team, not another team's", async () => {
    // Two extra games for position 1 (the replaced team) make it play 8 games, against 7, 7 and 6.
    const games: [number, number][] = [...SEASON_2025.games, [1, 0], [1, 2]];
    const answer = answerOf(
      await seasonOutcome(builtState(), [], { "seasons/2025-26.json": { ...SEASON_2025, games } }),
    );
    expect(answer.games).toBe(8);
    expect(answer.games).toBe(games.filter(([h, a]) => h === 1 || a === 1).length);
  });

  it("gives the tiers of the simulator entry of meta.json, the seed of the state and the simulated seasons", async () => {
    const answer = answerOf(await seasonOutcome(builtState({ seed: 7 })));
    expect(answer.tiers).toEqual(FIXTURE_META.provenance.simulator.tiers);
    expect(answer.seed).toBe(7);
    expect(answer.seasons).toBe(SEASON_INDEX.model.sims);
  });

  it("names the built team's unrated players with minutes, and no others", async () => {
    // 108 has no rating and plays 18.91 minutes for the built team.
    const answer = answerOf(await seasonOutcome(builtState()));
    expect(answer.unrated).toEqual([108]);
  });

  it("gives the win counts ascending, adding up to the simulated seasons", async () => {
    const answer = answerOf(await seasonOutcome(builtState()));
    const wins = answer.winCounts.map((entry) => entry.wins);
    expect(wins).toEqual([...wins].sort((a, b) => a - b));
    expect(answer.winCounts.reduce((sum, entry) => sum + entry.seasons, 0)).toBe(SEASON_INDEX.model.sims);
  });

  it("gives the built team's place and its shares, first within top eight within one", async () => {
    const answer = answerOf(await seasonOutcome(builtState()));
    expect(answer.place.average).toBeGreaterThanOrEqual(1);
    expect(answer.place.first).toBeLessThanOrEqual(answer.place.topEight);
    expect(answer.place.topEight).toBeLessThanOrEqual(1);
  });

  it("gives a stronger built team more wins than a weaker one, from the same replaced row", async () => {
    // Each 2012-13 team in turn replaces team 2 of 2025-26: the mean wins must order like the nets.
    const ratings = await ratingsOf();
    const candidates = SEASON_2012.teams.map((team) => {
      const net = netRowOf(team.roster, ratings);
      return { team, net: mean([...net]) };
    });
    const strongest = candidates.reduce((a, b) => (b.net > a.net ? b : a));
    const weakest = candidates.reduce((a, b) => (b.net < a.net ? b : a));
    expect(strongest.net).toBeGreaterThan(weakest.net);
    const winsOf = async (id: number): Promise<number> => {
      const picked = SEASON_2012.teams.find((team) => team.id === id);
      const slots = (picked?.roster ?? []).map((slot) => ({ ...slot }));
      return answerOf(await seasonOutcome(builtState({ team: id, slots }))).wins.point;
    };
    expect(await winsOf(strongest.team.id)).toBeGreaterThan(await winsOf(weakest.team.id));
  });

  it("gives the built team a range around its mean", async () => {
    const answer = answerOf(await seasonOutcome(builtState()));
    expect(answer.wins.lo).toBeLessThanOrEqual(answer.wins.point);
    expect(answer.wins.point).toBeLessThanOrEqual(answer.wins.hi);
  });
});
