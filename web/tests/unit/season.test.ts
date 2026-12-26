/**
 * The season model: the per-game chance and the season wins, against the Python run that wrote
 * web/tests/golden/season.json. The TypeScript run uses its own random numbers, so the season
 * numbers are compared within the Monte Carlo standard errors of both runs, not to the digit.
 */
import { describe, expect, it } from "vitest";

import seasonGolden from "../golden/season.json";
import { gameWinChance, possessionCount, simulateSeason, type SeasonInput } from "@/lib/model/season";
import { runSeasonRequest } from "@/lib/model/seasonRun";
import { runSeasonInWorker } from "@/lib/model/seasonClient";
import type { WorkerPort } from "@/lib/model/simulateClient";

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

/** Standard error of the mean of independent seasons: the sample spread over root n. */
function meanSe(values: readonly number[]): number {
  const m = mean(values);
  const variance = values.reduce((acc, v) => acc + (v - m) ** 2, 0) / (values.length - 1);
  return Math.sqrt(variance / values.length);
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

describe("the season simulation against the golden run", () => {
  const input = goldenInput();
  const result = simulateSeason(input);
  const teams = input.teams;
  const expected = seasonGolden.expected;
  const seasons = input.sims;

  it("gives every team a mean within four combined standard errors of Python's", () => {
    expected.mean.forEach((saved, t) => {
      const values = column(result.wins, teams, t);
      const se = Math.hypot(meanSe(values), expected.meanSe[t] ?? NaN);
      expect(Math.abs(mean(values) - saved)).toBeLessThan(4 * se);
    });
  });

  it("puts the same share of seasons at or below each low end, within four standard errors", () => {
    expected.lo.forEach((low, t) => {
      const values = column(result.wins, teams, t);
      const share = values.filter((v) => v <= low).length / seasons;
      const p = expected.loShare[t] ?? NaN;
      // Two independent runs: the binomial standard error of each share, added in variance.
      const se = Math.sqrt(p * (1 - p) * (1 / seasons + 1 / seasonGolden.sims));
      expect(Math.abs(share - p)).toBeLessThan(4 * se);
    });
  });

  it("puts the same share of seasons at or above each high end, within four standard errors", () => {
    expected.hi.forEach((high, t) => {
      const values = column(result.wins, teams, t);
      const share = values.filter((v) => v >= high).length / seasons;
      const p = expected.hiShare[t] ?? NaN;
      const se = Math.sqrt(p * (1 - p) * (1 / seasons + 1 / seasonGolden.sims));
      expect(Math.abs(share - p)).toBeLessThan(4 * se);
    });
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
    const run = runSeasonInWorker(() => port, input, new AbortController().signal);
    expect(port.posted).toEqual([{ input }]);
    port.onmessage?.({ data: { answer: { wins: new Int32Array(10), place: new Uint8Array(5) } } } as MessageEvent);
    await expect(run).resolves.toMatchObject({ wins: expect.any(Int32Array) });
    expect(port.terminations).toBe(1);
  });

  it("rejects with the worker's error text and ends the worker", async () => {
    const port = new FakePort();
    const run = runSeasonInWorker(() => port, smallInput([[0, 0]]), new AbortController().signal);
    port.onmessage?.({ data: { error: "sigma must be positive" } } as MessageEvent);
    await expect(run).rejects.toThrow("sigma must be positive");
    expect(port.terminations).toBe(1);
  });

  it("ends the worker and rejects with an AbortError when the signal aborts mid-run", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const run = runSeasonInWorker(() => port, smallInput([[0, 0]]), controller.signal);
    controller.abort();
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    expect(port.terminations).toBe(1);
  });

  it("makes no worker for a signal that has already aborted", async () => {
    let made = 0;
    const controller = new AbortController();
    controller.abort();
    const run = runSeasonInWorker(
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
