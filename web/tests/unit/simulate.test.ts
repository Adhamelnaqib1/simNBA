import { describe, expect, it, vi } from "vitest";

import simGolden from "../golden/simulate.json";
import usageGolden from "../golden/usage_adjust.json";
import tiltGolden from "../golden/tilt.json";
import { createRng } from "@/lib/model/rng";
import type { SimFile, UnitTable, UsageCurve } from "@/lib/data/types";
import { runSimulation, usageAdjustmentFor } from "@/lib/model/simulateRun";
import { usageOfFive } from "@/lib/model/usage";
import { type WorkerPort, runInWorker } from "@/lib/model/runInWorker";
import {
  fivesSource,
  percentile,
  possessionCounts,
  pointsCdf,
  sampleLineups,
  simulate,
  tilt,
  wilsonInterval,
  type SimInput,
  type SimSide,
} from "@/lib/model/simulate";

/** One player's usage row as the usage table holds it; null is a missing share. */
type UsageRow = { usg: number | null; shot: number | null };

describe("seeded generator (xoshiro128**)", () => {
  it("gives the same stream for the same seed and stream", () => {
    const a = createRng(42, 0);
    const b = createRng(42, 0);
    for (let i = 0; i < 1000; i += 1) expect(a.next()).toBe(b.next());
  });

  it("gives a different stream for another seed", () => {
    const a = createRng(42, 0);
    const b = createRng(43, 0);
    let same = 0;
    for (let i = 0; i < 1000; i += 1) if (a.next() === b.next()) same += 1;
    expect(same).toBeLessThan(5);
  });

  it("keeps the streams of one seed apart", () => {
    const a = createRng(42, 0);
    const b = createRng(42, 1);
    let same = 0;
    for (let i = 0; i < 1000; i += 1) if (a.next() === b.next()) same += 1;
    expect(same).toBeLessThan(5);
  });

  it("returns uniforms on [0, 1) with mean 1/2 and variance 1/12 over 1e6 draws", () => {
    const rng = createRng(42, 7);
    let sum = 0;
    let sumSq = 0;
    let outside = 0;
    for (let i = 0; i < 1_000_000; i += 1) {
      const u = rng.next();
      if (!(u >= 0 && u < 1)) outside += 1;
      sum += u;
      sumSq += u * u;
    }
    expect(outside).toBe(0);
    const mean = sum / 1_000_000;
    const variance = sumSq / 1_000_000 - mean * mean;
    expect(Math.abs(mean - 0.5)).toBeLessThan(0.002);
    expect(Math.abs(variance - 1 / 12)).toBeLessThan(0.001);
  });

  it("has near-zero correlation between two streams", () => {
    const a = createRng(42, 0);
    const b = createRng(42, 1);
    const n = 100_000;
    let sa = 0;
    let sb = 0;
    let sab = 0;
    for (let i = 0; i < n; i += 1) {
      const x = a.next() - 0.5;
      const y = b.next() - 0.5;
      sa += x * x;
      sb += y * y;
      sab += x * y;
    }
    expect(Math.abs(sab / Math.sqrt(sa * sb))).toBeLessThan(0.02);
  });

  it("rejects a seed that is not a 32-bit non-negative integer", () => {
    expect(() => createRng(-1, 0)).toThrow(RangeError);
    expect(() => createRng(1.5, 0)).toThrow(RangeError);
    expect(() => createRng(2 ** 32, 0)).toThrow(RangeError);
  });
});

describe("points CDF table", () => {
  it("interpolates between grid rows to the exact tilted CDF within 1e-6 off the grid", () => {
    for (const mu of [0.6, 1.1234567, 1.13, 2.71828, 3.2]) {
      const exact = tilt(tiltGolden.pi, mu);
      let acc = 0;
      const cumulative = exact.slice(0, 4).map((p) => {
        acc += p;
        return acc;
      });
      const interpolated = pointsCdf(tiltGolden.pi as SimFile["pi"], mu);
      cumulative.forEach((value, k) => {
        expect(Math.abs((interpolated[k] ?? NaN) - value)).toBeLessThan(1e-6);
      });
    }
  });
});

describe("exponential tilt", () => {
  it("matches the golden tilted distributions to 1e-9", () => {
    tiltGolden.mu.forEach((mu, row) => {
      const p = tilt(tiltGolden.pi, mu);
      tiltGolden.p[row]?.forEach((expected, k) => {
        expect(Math.abs((p[k] ?? NaN) - expected)).toBeLessThan(1e-9);
      });
    });
  });

  it("gives probabilities that sum to 1 and a mean equal to mu", () => {
    for (const mu of tiltGolden.mu) {
      const p = tilt(tiltGolden.pi, mu);
      const total = p.reduce((a, b) => a + b, 0);
      const mean = p.reduce((a, b, k) => a + k * b, 0);
      expect(Math.abs(total - 1)).toBeLessThan(1e-9);
      expect(Math.abs(mean - mu)).toBeLessThan(1e-9);
    }
  });

  it("returns pi itself when mu is the mean of pi", () => {
    const pi = tiltGolden.pi;
    const mean = pi.reduce((a, b, k) => a + k * b, 0);
    const p = tilt(pi, mean);
    pi.forEach((value, k) => expect(Math.abs((p[k] ?? NaN) - value)).toBeLessThan(1e-9));
  });

  it("rejects a mu outside the open support", () => {
    expect(() => tilt(tiltGolden.pi, 0)).toThrow(RangeError);
    expect(() => tilt(tiltGolden.pi, 4)).toThrow(RangeError);
  });

  it("rejects a pi that does not sum to 1", () => {
    expect(() => tilt([0.5, 0.5, 0.5, 0, 0], 1)).toThrow(RangeError);
  });
});

const MINUTES_240 = [48, 40, 36, 34, 30, 22, 14, 8, 8, 0];

function slotsOf(minutes: readonly number[]): { playerId: number; minutes: number }[] {
  return minutes.map((m, i) => ({ playerId: 100 + i, minutes: m }));
}

describe("sampled fives", () => {
  it("puts each player in a five with minutes over 48, within 4 standard errors", () => {
    const n = 200_000;
    const rows = sampleLineups(slotsOf(MINUTES_240), 48, n, createRng(42, 3));
    const count = new Map<number, number>();
    for (const row of rows) {
      for (const pid of row.players) count.set(pid, (count.get(pid) ?? 0) + row.weight);
    }
    MINUTES_240.forEach((minutes, i) => {
      const share = minutes / 48;
      const seen = count.get(100 + i) ?? 0;
      const se = Math.sqrt((share * (1 - share)) / n);
      expect(Math.abs(seen / n - share)).toBeLessThanOrEqual(4 * se + 1e-12);
    });
  });

  it("never puts a player in a five twice, and every five has five players", () => {
    const rows = sampleLineups(slotsOf(MINUTES_240), 48, 20_000, createRng(42, 4));
    for (const row of rows) {
      expect(row.players).toHaveLength(5);
      expect(new Set(row.players).size).toBe(5);
    }
  });

  it("has a 48-minute player in every five and a 0-minute player in none", () => {
    const minutes = [48, 40, 36, 34, 30, 22, 14, 8, 8, 0, 0];
    const rows = sampleLineups(slotsOf(minutes), 48, 20_000, createRng(42, 5));
    for (const row of rows) {
      expect(row.players).toContain(100);
      expect(row.players).not.toContain(109);
      expect(row.players).not.toContain(110);
    }
  });

  it("counts every draw once: the weights add up to n", () => {
    const rows = sampleLineups(slotsOf(MINUTES_240), 48, 5_000, createRng(42, 6));
    expect(rows.reduce((acc, row) => acc + row.weight, 0)).toBe(5_000);
  });

  it("is the same for the same seed", () => {
    const a = sampleLineups(slotsOf(MINUTES_240), 48, 2_000, createRng(42, 7));
    const b = sampleLineups(slotsOf(MINUTES_240), 48, 2_000, createRng(42, 7));
    expect(a).toEqual(b);
  });

  it("rejects shares that do not add up to 5 players", () => {
    expect(() => sampleLineups(slotsOf([40, 40, 40, 40, 40]), 48, 10, createRng(42, 8))).toThrow(
      RangeError,
    );
  });

  it("rejects fewer than five players with minutes", () => {
    expect(() => sampleLineups(slotsOf([48, 48, 48, 48, 0]), 48, 10, createRng(42, 9))).toThrow(
      RangeError,
    );
  });
});

describe("which fives a side uses", () => {
  const check = (verdict: "sampled_ok" | "sampled_worse") => ({
    verdict,
    difference: 0,
    z: 0,
    n: 0,
    note: "",
  });
  const units = { o: { fives: [], weights: [] }, d: { fives: [], weights: [] }, players: [] };
  const real = { slots: [], pace: 100, units };
  const changed = { slots: [], pace: 100, units: null };

  it("samples an unchanged team when the check says sampled_ok", () => {
    expect(fivesSource(real, check("sampled_ok"))).toBe("sampled");
  });

  it("uses the real units of an unchanged team when the check says sampled_worse", () => {
    expect(fivesSource(real, check("sampled_worse"))).toBe("real");
  });

  it("always samples a changed team", () => {
    expect(fivesSource(changed, check("sampled_ok"))).toBe("sampled");
    expect(fivesSource(changed, check("sampled_worse"))).toBe("sampled");
  });
});

// ---------------------------------------------------------------- game simulator

const SIM_FILE: SimFile = {
  pi: [0.25, 0.45, 0.25, 0.04, 0.01],
  sims: 2000,
  seed: 42,
  regulationMinutes: 48,
  overtimeMinutes: 5,
  maxOvertimes: 20,
  lineupCheck: { verdict: "sampled_worse", difference: 0, z: 2, n: 1, note: "" },
};

const ONE_FIVE: UnitTable = { fives: [[0, 1, 2, 3, 4]], weights: [1] };

/** Two teams of five players each, one lineup per side, ratings constant over the draws. */
function twoTeams(homeRating: number, awayRating: number, games?: number): SimInput {
  const column = new Map(Array.from({ length: 10 }, (_, i) => [i + 1, i]));
  const draws = 4;
  const colsOf = (value: number): Float64Array[] =>
    Array.from({ length: 10 }, () => new Float64Array(draws).fill(value));
  const side = (players: number[], pace: number): SimSide => ({
    slots: [],
    pace,
    units: { o: ONE_FIVE, d: ONE_FIVE, players },
  });
  return {
    home: side([1, 2, 3, 4, 5], 100),
    away: side([6, 7, 8, 9, 10], 100),
    ratings: {
      o: colsOf(0).map((c, i) => (i < 5 ? new Float64Array(draws).fill(homeRating) : c)),
      d: colsOf(0).map((c, i) => (i >= 5 ? new Float64Array(draws).fill(awayRating) : c)),
      column,
    },
    league: { level: 113, home: 2.5 },
    sim: SIM_FILE,
    usage: new Map(),
    curve: { basis: "linear", center: 0, scale: 1, knots: [], coef: [] },
    seed: 42,
    games,
  };
}

const NO_USAGE = (): number => 0;

describe("possession counts", () => {
  it("rounds the regulation count half up and takes overtime from it", () => {
    expect(possessionCounts(100, 100, 48, 5)).toEqual({ regulation: 100, overtime: 10 });
    expect(possessionCounts(101, 100, 48, 5)).toEqual({ regulation: 101, overtime: 11 });
  });

  it("rounds the overtime count half up: 24 possessions give 2.5, so 3", () => {
    expect(possessionCounts(24, 24, 48, 5)).toEqual({ regulation: 24, overtime: 3 });
  });

  it("plays at least one possession of overtime", () => {
    expect(possessionCounts(1, 1, 48, 5)).toEqual({ regulation: 1, overtime: 1 });
  });

  it("uses the overtime length, not the regulation length, for overtime", () => {
    expect(possessionCounts(100, 100, 48, 5).overtime).toBeLessThan(
      possessionCounts(100, 100, 48, 5).regulation / 5,
    );
  });
});

describe("percentile", () => {
  // Values as numpy.percentile([1, 2, 3, 4, 10], q) with its default linear interpolation.
  const sample = [1, 2, 3, 4, 10];

  it("gives numpy's 2.5th percentile, 1.1", () => {
    expect(percentile(sample, 2.5)).toBeCloseTo(1.1, 12);
  });

  it("gives numpy's 97.5th percentile, 9.4", () => {
    expect(percentile(sample, 97.5)).toBeCloseTo(9.4, 12);
  });

  it("gives numpy's median, 3", () => {
    expect(percentile(sample, 50)).toBeCloseTo(3, 12);
  });
});

describe("simulate", () => {
  it("counts an unrated player as a zero rating, exactly", () => {
    const input = twoTeams(6, 0, 300);
    const column = new Map([...input.ratings.column].filter(([pid]) => pid !== 3));
    const unrated = { ...input, ratings: { ...input.ratings, column } };
    const zeroed = {
      ...input,
      ratings: {
        ...input.ratings,
        o: input.ratings.o.map((row, i) => (i === 2 ? new Float64Array(row.length) : row)),
      },
    };
    expect(simulate(unrated, NO_USAGE)).toEqual(simulate(zeroed, NO_USAGE));
  });

  it("labels each side's lineup source with that side", () => {
    const base = twoTeams(20, 0, 200);
    const sampledHome: SimSide = {
      slots: [1, 2, 3, 4, 5].map((playerId) => ({ playerId, minutes: 48 })),
      pace: 100,
      units: null,
    };
    const sampledAway: SimSide = {
      slots: [6, 7, 8, 9, 10].map((playerId) => ({ playerId, minutes: 48 })),
      pace: 100,
      units: null,
    };
    const hs = simulate({ ...base, home: sampledHome }, NO_USAGE);
    expect(hs.lineups).toEqual({ home: "sampled", away: "real" });
    expect(hs.margin.point).toBeGreaterThan(0);
    const as = simulate({ ...base, away: sampledAway }, NO_USAGE);
    expect(as.lineups).toEqual({ home: "real", away: "sampled" });
  });

  it("plays more than one overtime when the game is still level", () => {
    const base = twoTeams(0, 0, 3000);
    const fast = {
      ...base,
      home: { ...base.home, pace: 4 },
      away: { ...base.away, pace: 4 },
    };
    const levelAfter = (maxOvertimes: number): number => {
      const answer = simulate({ ...fast, sim: { ...SIM_FILE, maxOvertimes } }, NO_USAGE);
      return answer.margins.find((m) => m.margin === 0)?.games ?? 0;
    };
    const oneOvertime = levelAfter(1);
    const twentyOvertimes = levelAfter(20);
    expect(oneOvertime).toBeGreaterThan(0);
    expect(twentyOvertimes).toBeLessThan(oneOvertime / 10);
  });

  it("plays the overtime possession count, not the regulation count, after a level game", () => {
    // At pace 4 a game has 4 regulation possessions and 1 overtime possession, so one overtime
    // can move the margin by at most 4 points. Playing 4 more possessions would not.
    const base = twoTeams(0, 0, 1);
    const quick = {
      ...base,
      home: { ...base.home, pace: 4 },
      away: { ...base.away, pace: 4 },
    };
    const levelSeeds: number[] = [];
    for (let seed = 1; levelSeeds.length < 10 && seed <= 500; seed += 1) {
      const regulation = simulate({ ...quick, seed, sim: { ...SIM_FILE, maxOvertimes: 0 } }, NO_USAGE);
      if (regulation.margin.point === 0) levelSeeds.push(seed);
    }
    expect(levelSeeds.length).toBeGreaterThanOrEqual(10);
    for (const seed of levelSeeds) {
      const withOvertime = simulate({ ...quick, seed, sim: { ...SIM_FILE, maxOvertimes: 1 } }, NO_USAGE);
      expect(Math.abs(withOvertime.margin.point)).toBeLessThanOrEqual(4);
    }
  });

  it("gives the stronger team the higher win chance", () => {
    const answer = simulate(twoTeams(20, 0, 1000), NO_USAGE);
    expect(answer.homeWins.point).toBeGreaterThan(0.95);
    expect(answer.margin.point).toBeGreaterThan(0);
  });

  it("is identical for the same seed and differs for another seed", () => {
    const a = simulate(twoTeams(5, 0, 500), NO_USAGE);
    const b = simulate(twoTeams(5, 0, 500), NO_USAGE);
    const c = simulate({ ...twoTeams(5, 0, 500), seed: 43 }, NO_USAGE);
    expect(a).toEqual(b);
    expect(c.margin.point).not.toBe(a.margin.point);
  });

  it("mirrors the margin when home and away are swapped with home = 0", () => {
    const n = 2000;
    const base = { ...twoTeams(6, 0, n), league: { level: 113, home: 0 } };
    // Only home and away change places; the ratings of each player stay as they are.
    const swapped = { ...base, home: base.away, away: base.home };
    const forward = simulate(base, NO_USAGE);
    const backward = simulate(swapped, NO_USAGE);
    const se = (forward.margin.hi - forward.margin.lo) / 3.92 / Math.sqrt(n);
    const seBack = (backward.margin.hi - backward.margin.lo) / 3.92 / Math.sqrt(n);
    const combined = Math.sqrt(se * se + seBack * seBack);
    expect(Math.abs(forward.margin.point + backward.margin.point)).toBeLessThan(4 * combined);
  });

  it("reports margins for every whole point from the lowest to the highest, zeros included", () => {
    const answer = simulate(twoTeams(3, 0, 1500), NO_USAGE);
    const values = answer.margins.map((m) => m.margin);
    const lowest = values[0] ?? NaN;
    const highest = values[values.length - 1] ?? NaN;
    expect(values).toEqual(Array.from({ length: highest - lowest + 1 }, (_, i) => lowest + i));
    expect(answer.margins.reduce((acc, m) => acc + m.games, 0)).toBe(answer.games);
  });

  it("counts a game still level after the overtimes as half a win for each side", () => {
    const noOvertime = { ...twoTeams(0, 0, 1500), sim: { ...SIM_FILE, maxOvertimes: 0 } };
    const answer = simulate(noOvertime, NO_USAGE);
    const at = (value: number): number => answer.margins.find((m) => m.margin === value)?.games ?? 0;
    let above = 0;
    for (const m of answer.margins) if (m.margin > 0) above += m.games;
    expect(at(0)).toBeGreaterThan(0);
    expect(answer.homeWins.point).toBeCloseTo((above + 0.5 * at(0)) / answer.games, 12);
  });

  it("rejects a seed outside 32 bits", () => {
    expect(() => simulate({ ...twoTeams(0, 0, 10), seed: -1 }, NO_USAGE)).toThrow(RangeError);
  });

  it("rejects a non-finite offence draw instead of returning a result", () => {
    const input = twoTeams(5, 0, 10);
    const o = input.ratings.o.map((row, i) => (i === 0 ? new Float64Array([NaN, 0, 0, 0]) : row));
    expect(() => simulate({ ...input, ratings: { ...input.ratings, o } }, NO_USAGE)).toThrow(
      RangeError,
    );
  });

  it("rejects a non-finite defence draw instead of returning a result", () => {
    const input = twoTeams(5, 0, 10);
    const d = input.ratings.d.map((row, i) => (i === 7 ? new Float64Array([0, Infinity, 0, 0]) : row));
    expect(() => simulate({ ...input, ratings: { ...input.ratings, d } }, NO_USAGE)).toThrow(
      RangeError,
    );
  });

  it("rejects a non-finite home term", () => {
    expect(() =>
      simulate({ ...twoTeams(0, 0, 10), league: { level: 113, home: NaN } }, NO_USAGE),
    ).toThrow(RangeError);
  });

  it("rejects a side with no lineup weight", () => {
    const input = twoTeams(0, 0, 10);
    const empty = { ...input.home, units: { ...input.home.units!, o: { fives: [], weights: [] } } };
    expect(() => simulate({ ...input, home: empty }, NO_USAGE)).toThrow(RangeError);
  });
});

describe("Wilson interval on the win share", () => {
  it("matches the known value for 50 of 100", () => {
    const { lo, hi } = wilsonInterval(0.5, 100);
    expect(lo).toBeCloseTo(0.4038, 4);
    expect(hi).toBeCloseTo(0.5962, 4);
  });

  it("gives a range at 0 and at 1", () => {
    const zero = wilsonInterval(0, 2000);
    const one = wilsonInterval(1, 2000);
    expect(zero.lo).toBe(0);
    expect(zero.hi).toBeGreaterThan(0);
    expect(one.hi).toBe(1);
    expect(one.lo).toBeLessThan(1);
  });
});

// ---------------------------------------------------------------- the 50 golden match-ups

interface GoldenMatchup {
  readonly homeTeamId: number;
  readonly awayTeamId: number;
  readonly expected: { pHome: number; marginMean: number; marginLo: number; marginHi: number };
}

/** Real-unit tables of the golden file: one side per team, with its five-man units. */
function goldenSides(): { sides: Map<number, SimSide>; uAdjust: (five: readonly number[]) => number } {
  const adjust = new Map<string, number>();
  const sides = new Map<number, SimSide>();
  for (const team of simGolden.teams) {
    const rows = simGolden.lineups.filter((l) => l.teamId === team.id);
    const players = [...new Set(rows.flatMap((l) => l.players))].sort((a, b) => a - b);
    const table = (side: "o" | "d"): UnitTable => {
      const own = rows.filter((l) => l.side === side);
      return {
        fives: own.map((l) => l.players.map((pid) => players.indexOf(pid))),
        weights: own.map((l) => l.weight),
      };
    };
    for (const row of rows) {
      if (row.side === "o") adjust.set(row.players.join(","), row.uAdj);
    }
    sides.set(team.id, {
      slots: [],
      pace: team.pace,
      units: { o: table("o"), d: table("d"), players },
    });
  }
  return {
    sides,
    uAdjust: (five) => {
      const value = adjust.get(five.join(","));
      if (value === undefined) throw new RangeError(`no golden usage for five ${five.join(",")}`);
      return value;
    },
  };
}

function sideOf(sides: ReadonlyMap<number, SimSide>, teamId: number): SimSide {
  const side = sides.get(teamId);
  if (side === undefined) throw new RangeError(`no golden side for team ${teamId}`);
  return side;
}

describe("golden match-ups", () => {
  const { sides, uAdjust } = goldenSides();
  const ratings = {
    o: simGolden.players.map((_, c) =>
      Float64Array.from(simGolden.draws.o, (row) => row[c] ?? NaN),
    ),
    d: simGolden.players.map((_, c) =>
      Float64Array.from(simGolden.draws.d, (row) => row[c] ?? NaN),
    ),
    column: new Map(simGolden.players.map((pid, c) => [pid, c])),
  };
  const sim: SimFile = {
    pi: [...simGolden.pi] as SimFile["pi"],
    sims: simGolden.sims,
    seed: 42,
    regulationMinutes: 48,
    overtimeMinutes: 5,
    maxOvertimes: 20,
    lineupCheck: { verdict: "sampled_worse", difference: 0, z: 0, n: 0, note: "" },
  };
  const curve: UsageCurve = {
    basis: "spline",
    center: simGolden.curve.center,
    scale: simGolden.curve.scale,
    knots: simGolden.curve.knots,
    coef: simGolden.curve.coef,
  };
  const GAMES = 2000;
  // Largest gap, in points, between our 2.5th and 97.5th percentiles and golden's over the 50
  // match-ups at 2,000 games was 2 points when this bound was set. The bound is 3 points.
  const MARGIN_QUANTILE_TOLERANCE = 3;

  it("matches each golden margin percentile within the stated tolerance", () => {
    let worst = 0;
    simGolden.matchups.forEach((m: GoldenMatchup, i) => {
      const answer = simulate(
        {
          home: sideOf(sides, m.homeTeamId),
          away: sideOf(sides, m.awayTeamId),
          ratings,
          league: { level: simGolden.level, home: simGolden.home },
          sim,
          usage: new Map(),
          curve,
          seed: 42 + i,
          games: GAMES,
        },
        uAdjust,
      );
      worst = Math.max(
        worst,
        Math.abs(answer.margin.lo - m.expected.marginLo),
        Math.abs(answer.margin.hi - m.expected.marginHi),
      );
    });
    expect(worst).toBeLessThan(MARGIN_QUANTILE_TOLERANCE);
  }, 20_000);

  it("matches each golden win chance and margin within 4 combined Monte Carlo SEs", () => {
    const failures: string[] = [];
    const diffs: number[] = [];
    const diffVars: number[] = [];
    simGolden.matchups.forEach((m: GoldenMatchup, i) => {
      // A seed of its own per match-up: with one shared seed the 50 runs share their noise and
      // the mean signed difference below is no longer an average of independent errors.
      const answer = simulate(
        {
          home: sideOf(sides, m.homeTeamId),
          away: sideOf(sides, m.awayTeamId),
          ratings,
          league: { level: simGolden.level, home: simGolden.home },
          sim,
          usage: new Map(),
          curve,
          seed: 42 + i,
          games: GAMES,
        },
        uAdjust,
      );
      const pG = m.expected.pHome;
      const seG = Math.sqrt((pG * (1 - pG)) / simGolden.sims);
      const seT = Math.sqrt((answer.homeWins.point * (1 - answer.homeWins.point)) / GAMES);
      diffs.push(answer.homeWins.point - pG);
      diffVars.push(seG * seG + seT * seT);
      if (Math.abs(answer.homeWins.point - pG) > 4 * Math.sqrt(seG * seG + seT * seT)) {
        failures.push(`match-up ${i}: win chance`);
      }
      const sdG = (m.expected.marginHi - m.expected.marginLo) / 3.92;
      const sdT = (answer.margin.hi - answer.margin.lo) / 3.92;
      const seM = Math.sqrt((sdG * sdG) / simGolden.sims + (sdT * sdT) / GAMES);
      if (Math.abs(answer.margin.point - m.expected.marginMean) > 4 * seM) {
        failures.push(`match-up ${i}: margin mean`);
      }
    });
    expect(failures).toEqual([]);
    const meanDiff = diffs.reduce((a, b) => a + b, 0) / diffs.length;
    const seMean = Math.sqrt(diffVars.reduce((a, b) => a + b, 0)) / diffs.length;
    expect(Math.abs(meanDiff)).toBeLessThan(2 * seMean);
  }, 20_000);
});

// ---------------------------------------------------------------- the worker client

/** A worker stand-in: the test delivers the replies, and records what the client did. */
class FakePort implements WorkerPort {
  readonly posted: unknown[] = [];
  terminations = 0;
  /** When set, postMessage throws it, as a DataCloneError would. */
  postError: Error | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: ((event: MessageEvent) => void) | null = null;
  get terminated(): boolean {
    return this.terminations > 0;
  }
  postMessage(message: unknown): void {
    if (this.postError !== null) throw this.postError;
    this.posted.push(message);
  }
  terminate(): void {
    this.terminations += 1;
  }
}

describe("worker client", () => {
  const answer = {
    homeWins: { point: 0.5, lo: 0.4, hi: 0.6 },
    margin: { point: 0, lo: -3, hi: 3 },
    margins: [{ margin: 0, games: 1 }],
    games: 1,
    seed: 42,
    lineups: { home: "real", away: "sampled" },
  } as const;

  it("resolves with the worker's answer and ends the worker", async () => {
    const port = new FakePort();
    const run = runInWorker(() => port, twoTeams(0, 0, 10), new AbortController().signal);
    port.onmessage?.({ data: { answer } } as MessageEvent);
    await expect(run).resolves.toEqual(answer);
    expect(port.terminated).toBe(true);
  });

  it("rejects with the worker's error text", async () => {
    const port = new FakePort();
    const run = runInWorker(() => port, twoTeams(0, 0, 10), new AbortController().signal);
    port.onmessage?.({ data: { error: "usage curve not connected" } } as MessageEvent);
    await expect(run).rejects.toThrow("usage curve not connected");
    expect(port.terminated).toBe(true);
  });

  it("rejects and ends the worker when the request cannot be posted", async () => {
    const port = new FakePort();
    port.postError = new DOMException("could not be cloned", "DataCloneError");
    const run = runInWorker(() => port, twoTeams(0, 0, 10), new AbortController().signal);
    await expect(run).rejects.toMatchObject({ name: "DataCloneError" });
    expect(port.terminations).toBe(1);
  });

  it("rejects and ends the worker when the worker reports an error event", async () => {
    const port = new FakePort();
    const run = runInWorker(() => port, twoTeams(0, 0, 10), new AbortController().signal);
    port.onerror?.({ message: "worker crashed" } as ErrorEvent);
    await expect(run).rejects.toThrow("worker crashed");
    expect(port.terminations).toBe(1);
  });

  it("rejects and ends the worker when a message cannot be decoded", async () => {
    const port = new FakePort();
    const run = runInWorker(() => port, twoTeams(0, 0, 10), new AbortController().signal);
    port.onmessageerror?.({} as MessageEvent);
    await expect(run).rejects.toThrow();
    expect(port.terminations).toBe(1);
  });

  it("removes its abort listener once the run ends", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const added = vi.spyOn(controller.signal, "addEventListener");
    const removed = vi.spyOn(controller.signal, "removeEventListener");
    const run = runInWorker(() => port, twoTeams(0, 0, 10), controller.signal);
    port.onmessage?.({ data: { answer: { homeWins: { point: 0.5, lo: 0, hi: 1 } } } } as MessageEvent);
    await run.catch(() => undefined);
    controller.abort();
    // The listener the run added is the one it removed: removing another would leave it attached.
    const listener = added.mock.calls.find(([type]) => type === "abort")?.[1];
    expect(listener).toBeDefined();
    expect(removed).toHaveBeenCalledWith("abort", listener);
    expect(port.terminations).toBe(1);
  });

  it("removes its abort listener when the worker fails", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const added = vi.spyOn(controller.signal, "addEventListener");
    const removed = vi.spyOn(controller.signal, "removeEventListener");
    const run = runInWorker(() => port, twoTeams(0, 0, 10), controller.signal);
    port.onerror?.({ message: "boom" } as ErrorEvent);
    await run.catch(() => undefined);
    controller.abort();
    // The listener the run added is the one it removed: removing another would leave it attached.
    const listener = added.mock.calls.find(([type]) => type === "abort")?.[1];
    expect(listener).toBeDefined();
    expect(removed).toHaveBeenCalledWith("abort", listener);
    expect(port.terminations).toBe(1);
  });

  it("aborting ends the worker at once and rejects with an AbortError", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const run = runInWorker(() => port, twoTeams(0, 0, 10), controller.signal);
    controller.abort();
    expect(port.terminated).toBe(true);
    const error = await run.catch((e: unknown) => e);
    expect(error).toBeInstanceOf(DOMException);
    expect((error as DOMException).name).toBe("AbortError");
  });

  it("does not start a worker for a signal that has already aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    let made = 0;
    const run = runInWorker(
      () => {
        made += 1;
        return new FakePort();
      },
      twoTeams(0, 0, 10),
      controller.signal,
    );
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    expect(made).toBe(0);
  });

  it("gives each caller its own worker", () => {
    const ports: FakePort[] = [];
    const make = (): FakePort => {
      const port = new FakePort();
      ports.push(port);
      return port;
    };
    const input = twoTeams(0, 0, 10);
    runInWorker(make, input, new AbortController().signal).catch(() => undefined);
    runInWorker(make, input, new AbortController().signal).catch(() => undefined);
    expect(ports).toHaveLength(2);
    expect(ports[0]).not.toBe(ports[1]);
  });
});

// ---------------------------------------------------------------- usage adjustment and the worker's run

describe("usage adjustment of a five", () => {
  const curve: UsageCurve = {
    basis: "spline",
    center: usageGolden.curve.center,
    scale: usageGolden.curve.scale,
    knots: usageGolden.curve.knots,
    coef: usageGolden.curve.coef,
  };
  const usage = new Map<number, { usg: number; shot: number }>();
  for (const five of usageGolden.fives) {
    for (const p of five.players) {
      if (p.usg !== null && p.shot !== null) usage.set(p.id, { usg: p.usg, shot: p.shot });
    }
  }

  it("matches the golden U of each five from the spline curve to 1e-9", () => {
    const adjust = usageAdjustmentFor(usage, curve);
    for (const five of usageGolden.fives) {
      const ids = five.players.map((p) => p.id);
      if (five.players.every((p) => p.usg !== null && p.shot !== null)) {
        expect(Math.abs(adjust(ids) - five.u)).toBeLessThan(1e-9);
      }
    }
  });

  it("gives U = 0 for a five with a player missing from the usage table, as simulator.py does", () => {
    const missing = usageGolden.fives.find((f) => f.players.some((p) => p.usg === null));
    expect(missing).toBeDefined();
    const adjust = usageAdjustmentFor(usage, curve);
    expect(adjust((missing?.players ?? []).map((p) => p.id))).toBe(0);
  });

  const fiveZeroIds = (): number[] => {
    const ids = usageGolden.fives[0]?.players.map((p) => p.id) ?? [];
    if (ids.length !== 5) throw new Error("golden five 0 must have five players");
    return ids;
  };
  /** The usage table with the first player of golden five 0 given `row`. */
  const withFirstPlayer = (row: UsageRow): ReadonlyMap<number, UsageRow> => {
    const first = fiveZeroIds()[0] ?? 0;
    return new Map<number, UsageRow>([...usage, [first, row]]);
  };

  it("gives U = 0 for a five with a null usage or shot share, without imputing it", () => {
    const ids = fiveZeroIds();
    expect(usageAdjustmentFor(withFirstPlayer({ usg: null, shot: 0.2 }), curve)(ids)).toBe(0);
    expect(usageAdjustmentFor(withFirstPlayer({ usg: 0.2, shot: null }), curve)(ids)).toBe(0);
  });

  it("refuses a NaN or infinite usage or shot share with a RangeError, never as missing", () => {
    const ids = fiveZeroIds();
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY]) {
      const badUsage = usageAdjustmentFor(withFirstPlayer({ usg: bad, shot: 0.2 }), curve);
      const badShot = usageAdjustmentFor(withFirstPlayer({ usg: 0.2, shot: bad }), curve);
      expect(() => badUsage(ids)).toThrow(RangeError);
      expect(() => badShot(ids)).toThrow(RangeError);
    }
  });
});

describe("the worker's run, without a Worker", () => {
  const curve: UsageCurve = {
    basis: "spline",
    center: usageGolden.curve.center,
    scale: usageGolden.curve.scale,
    knots: usageGolden.curve.knots,
    coef: usageGolden.curve.coef,
  };

  it("answers a request with the real curve", () => {
    const input = { ...twoTeams(5, 0, 200), curve };
    const reply = runSimulation({ input });
    expect("answer" in reply).toBe(true);
  });

  it("runs the simulation with U(L) from the usage table and the curve, not with zero", () => {
    // Usage 0.3 for everyone makes each five's usage 1.5, so each player's efficiency moves
    // along the curve by a non-zero U: a runner that ignored the usage would not match this.
    const linear: UsageCurve = { basis: "linear", center: 0, scale: 1, knots: [], coef: [1] };
    const usage = new Map<number, UsageRow>(
      Array.from({ length: 10 }, (_, i) => [i + 1, { usg: 0.3, shot: 0.2 }]),
    );
    const input = { ...twoTeams(5, 0, 300), usage, curve: linear };
    const expectedU = (five: readonly number[]): number => {
      const result = usageOfFive(
        linear,
        five.map((pid) => usage.get(pid) ?? { usg: null, shot: null }),
      );
      if (result === null) throw new Error("every player in this test has a usage row");
      return result.effect;
    };
    const reply = runSimulation({ input });
    expect(reply).toEqual({ answer: simulate(input, expectedU) });
    expect(reply).not.toEqual({ answer: simulate(input, NO_USAGE) });
  });

  it("reports an invalid request as an error reply, not as a throw", () => {
    const input = twoTeams(5, 0, 10);
    const o = input.ratings.o.map((row, i) => (i === 0 ? new Float64Array([NaN, 0, 0, 0]) : row));
    const reply = runSimulation({ input: { ...input, ratings: { ...input.ratings, o } } });
    expect("error" in reply && reply.error.length > 0).toBe(true);
  });
});
