import { describe, expect, it } from "vitest";

import normalGolden from "../golden/normal.json";
import usageGolden from "../golden/usage.json";
import projectionGolden from "../golden/projection.json";
import usageAdjustGolden from "../golden/usage_adjust.json";
import { mixtureEnds } from "@/lib/model/mixture";
import { normalCdf, normalPpf } from "@/lib/model/normal";
import {
  changeBetween,
  playerImpact,
  projectTeam,
  type RatingTable,
  slotsProblem,
  unratedOf,
} from "@/lib/model/project";
import { usageGain, usageOfFive } from "@/lib/model/usage";
import type { Draws } from "@/lib/data/load";
import type { League, Player, Slot, UsageCurve } from "@/lib/data/types";
import type { Estimate, Ratings } from "@/lib/results/types";

/** Relative error against a reference value (absolute error when the reference is 0). */
function relErr(actual: number, expected: number): number {
  const scale = Math.abs(expected) === 0 ? 1 : Math.abs(expected);
  return Math.abs(actual - expected) / scale;
}

/**
 * Absolute error relative to max(1, |expected|). Used where the golden value can be near zero
 * (g at the anchor, a fitted effect), where a purely relative error would not be meaningful.
 */
function mixedErr(actual: number, expected: number): number {
  return Math.abs(actual - expected) / Math.max(1, Math.abs(expected));
}

describe("normal cdf and ppf against scipy", () => {
  it("cdf matches scipy to 1e-9 relative on z = -8 to 8, tails included", () => {
    normalGolden.z.forEach((z, i) => {
      expect(relErr(normalCdf(z), normalGolden.cdf[i] ?? NaN), `z=${z}`).toBeLessThanOrEqual(1e-9);
    });
  });

  it("ppf matches scipy to 1e-9 relative at p from 1e-12 to 1 - 1e-12", () => {
    normalGolden.p.forEach((p, i) => {
      expect(relErr(normalPpf(p), normalGolden.ppf[i] ?? NaN), `p=${p}`).toBeLessThanOrEqual(
        1e-9,
      );
    });
  });

  it("ppf inverts cdf on the lower half of the grid", () => {
    normalGolden.z
      .filter((z) => z <= 0)
      .forEach((z) => {
        expect(relErr(normalPpf(normalCdf(z)), z), `z=${z}`).toBeLessThanOrEqual(1e-9);
      });
  });

  it("is exactly symmetric about 0 for the cdf", () => {
    expect(normalCdf(0)).toBe(0.5);
    expect(normalCdf(1.3) + normalCdf(-1.3)).toBeCloseTo(1, 15);
  });

  it("rejects probabilities outside (0, 1)", () => {
    expect(() => normalPpf(0)).toThrow(RangeError);
    expect(() => normalPpf(1)).toThrow(RangeError);
    expect(() => normalPpf(Number.NaN)).toThrow(RangeError);
  });
});

describe("mixtureEnds", () => {
  it("is the normal interval for a single draw", () => {
    const { lo, hi } = mixtureEnds(Float64Array.of(4), 2);
    expect(lo).toBeCloseTo(4 + 2 * normalPpf(0.025), 9);
    expect(hi).toBeCloseTo(4 + 2 * normalPpf(0.975), 9);
  });

  it("puts exactly 2.5% and 97.5% of the equal mixture below its ends", () => {
    const means = Float64Array.from([-3, 0.5, 1, 7.25, 7.5, 12]);
    const sd = 1.75;
    const mass = (x: number): number => {
      let total = 0;
      for (const m of means) total += normalCdf((x - m) / sd);
      return total / means.length;
    };
    const { lo, hi } = mixtureEnds(means, sd);
    expect(mass(lo)).toBeCloseTo(0.025, 10);
    expect(mass(hi)).toBeCloseTo(0.975, 10);
  });

  it("shifts with the means and does not depend on their order", () => {
    const means = Float64Array.from([10, 13, 9.5, 11]);
    const shifted = Float64Array.from([110, 113, 109.5, 111]);
    const base = mixtureEnds(means, 2);
    const moved = mixtureEnds(shifted, 2);
    const reordered = mixtureEnds(Float64Array.from([11, 9.5, 13, 10]), 2);
    expect(moved.lo).toBeCloseTo(base.lo + 100, 9);
    expect(moved.hi).toBeCloseTo(base.hi + 100, 9);
    expect(reordered).toEqual(base);
  });

  it("does not change its input", () => {
    const means = Float64Array.from([1, 2, 3]);
    mixtureEnds(means, 1);
    expect(Array.from(means)).toEqual([1, 2, 3]);
  });

  it("refuses an empty list, a non-positive sd and a non-finite mean", () => {
    expect(() => mixtureEnds(new Float64Array(0), 1)).toThrow(RangeError);
    expect(() => mixtureEnds(Float64Array.of(1), 0)).toThrow(RangeError);
    expect(() => mixtureEnds(Float64Array.of(Number.NaN), 1)).toThrow(RangeError);
  });
});

describe("usage curve g and the usage rescale U", () => {
  const bases = ["linear", "quadratic", "spline"] as const;
  const curveOf = (basis: (typeof bases)[number]): UsageCurve => {
    const record = usageGolden.curves[basis];
    return {
      basis,
      center: record.center,
      scale: record.scale,
      knots: [...record.knots],
      coef: [...record.coef],
    };
  };

  it.each(bases)("g matches the Python curve on the 41-usage grid (%s basis)", (basis) => {
    const record = usageGolden.curves[basis];
    const curve = curveOf(basis);
    record.usage.forEach((u, i) => {
      expect(mixedErr(usageGain(curve, u), record.g[i] ?? NaN), `u=${u}`).toBeLessThanOrEqual(1e-9);
    });
  });

  it("g is zero at the centre (the anchor)", () => {
    expect(usageGain(curveOf("spline"), usageGolden.curves.spline.center)).toBeCloseTo(0, 12);
  });

  it("U matches the Python rescale for ten fives, a missing usage giving null", () => {
    const curve = {
      basis: usageAdjustGolden.curve.basis,
      center: usageAdjustGolden.curve.center,
      scale: usageAdjustGolden.curve.scale,
      knots: [...usageAdjustGolden.curve.knots],
      coef: [...usageAdjustGolden.curve.coef],
    } as UsageCurve;
    usageAdjustGolden.fives.forEach((five, k) => {
      const answer = usageOfFive(curve, five.players);
      const missing = five.players.some((p) => p.usg === null || p.shot === null);
      if (missing) {
        expect(answer, `five ${k}`).toBeNull();
        expect(five.u, `five ${k}`).toBe(0);
        return;
      }
      expect(answer, `five ${k}`).not.toBeNull();
      expect(mixedErr(answer?.effect ?? NaN, five.u), `five ${k}`).toBeLessThanOrEqual(1e-9);
      const total = five.players.reduce((sum, p) => sum + (p.usg ?? 0), 0);
      expect(mixedErr(answer?.total ?? NaN, total), `five ${k} total`).toBeLessThanOrEqual(1e-9);
    });
  });

  it("refuses a five that is not five players", () => {
    const curve = curveOf("linear");
    const four = [0.2, 0.2, 0.2, 0.2].map((usg) => ({ usg, shot: 0.2 }));
    expect(() => usageOfFive(curve, four)).toThrow(RangeError);
  });
});

/** The projection golden as the app sees it: a rating table, a league and the team rosters. */
const golden = projectionGolden;
const draws: Draws = {
  draws: golden.draws.o.length,
  offence: golden.drawPlayers.map((_, k) => Float64Array.from(golden.draws.o, (row) => row[k] ?? NaN)),
  defence: golden.drawPlayers.map((_, k) => Float64Array.from(golden.draws.d, (row) => row[k] ?? NaN)),
};
const players = new Map<number, Player>(
  golden.players.map((p) => [
    p.id,
    {
      id: p.id,
      name: `player ${p.id}`,
      pos: null,
      lastSeason: golden.season,
      teams: [],
      draw: p.draw,
      o: p.o,
      d: p.d,
      poss: null,
      usg: null,
      shot: null,
    },
  ]),
);
const table: RatingTable = { players, draws };
const usageCurve = usageGolden.curves.spline;
const league: League = {
  season: golden.season,
  level: golden.level,
  home: golden.home,
  pace: 0, // not used by the projection
  oBar: golden.league.oBar,
  dBar: golden.league.dBar,
  oBarDraws: golden.league.oBarDraws,
  dBarDraws: golden.league.dBarDraws,
  noiseSd: golden.noiseSd,
  missSd: golden.missSd,
  changeMissSd: golden.changeMissSd,
  usage: { basis: "spline", center: usageCurve.center, scale: usageCurve.scale, knots: usageCurve.knots, coef: usageCurve.coef },
};
const RATINGS = ["ortg", "drtg", "net"] as const;

function slotsOf(roster: readonly { playerId: number; minutes: number }[]): Slot[] {
  return roster.map((s) => ({ playerId: s.playerId, minutes: s.minutes }));
}

function teamSlots(teamId: number): Slot[] {
  const team = golden.teams.find((t) => t.id === teamId);
  if (!team) throw new Error(`no golden team ${teamId}`);
  return slotsOf(team.roster);
}

function expectEstimate(actual: Estimate, expected: { point: number; lo: number; hi: number }, label: string): void {
  expect(mixedErr(actual.point, expected.point), `${label} point`).toBeLessThanOrEqual(1e-6);
  expect(mixedErr(actual.lo, expected.lo), `${label} lo`).toBeLessThanOrEqual(1e-6);
  expect(mixedErr(actual.hi, expected.hi), `${label} hi`).toBeLessThanOrEqual(1e-6);
}

describe("team projection against the Python golden", () => {
  it("points and exact mixture ends match for all six teams", () => {
    golden.teams.forEach((team, i) => {
      const ratings: Ratings = projectTeam(teamSlots(team.id), table, league);
      const point = golden.points[i];
      const ends = golden.ends[i];
      expect(point?.teamId).toBe(team.id);
      for (const r of RATINGS) {
        expectEstimate(
          ratings[r],
          { point: point?.[r] ?? NaN, lo: ends?.[r][0] ?? NaN, hi: ends?.[r][1] ?? NaN },
          `team ${team.id} ${r}`,
        );
      }
    });
  });

  it("the 1,000,000-row project_teams cross-check agrees within 0.05", () => {
    golden.teams.forEach((team, i) => {
      const ratings = projectTeam(teamSlots(team.id), table, league);
      const cross = golden.projectTeams[i];
      for (const r of RATINGS) {
        expect(Math.abs(ratings[r].lo - (cross?.[r][0] ?? NaN)), `team ${team.id} ${r} lo`).toBeLessThanOrEqual(0.05);
        expect(Math.abs(ratings[r].hi - (cross?.[r][1] ?? NaN)), `team ${team.id} ${r} hi`).toBeLessThanOrEqual(0.05);
      }
    });
  });

  it("before and after changes match the golden pairs, including the zero-miss pair", () => {
    for (const pair of golden.pairs) {
      const before = slotsOf(pair.before);
      const after = slotsOf(pair.after);
      // Each pair carries the miss it was made with (zero for the percentile case).
      const pairLeague: League = { ...league, changeMissSd: pair.changeMissSd };
      const change = changeBetween(before, after, table, pairLeague);
      for (const r of RATINGS) {
        expectEstimate(change[r], pair.change[r], `${pair.name} ${r}`);
      }
    }
  });

  it("a player's own net impact matches the golden ranges, and an unrated player has none", () => {
    for (const row of golden.playerRanges) {
      const impact = playerImpact(row.id, table, league);
      expect(impact, `player ${row.id}`).not.toBeNull();
      if (impact) expectEstimate(impact, row.net, `player ${row.id}`);
    }
    expect(playerImpact(215, table, league)).toBeNull();
  });
});

describe("team projection properties", () => {
  const base = teamSlots(1);

  it("does not depend on the order of the slots", () => {
    const reversed = [...base].reverse();
    expect(projectTeam(reversed, table, league)).toEqual(projectTeam(base, table, league));
    expect(changeBetween(base, reversed, table, league)).toEqual(
      changeBetween(base, base, table, league),
    );
  });

  it("before equal to after gives exactly zero, both ends included", () => {
    const change = changeBetween(base, base, table, league);
    for (const r of RATINGS) {
      expect(change[r]).toEqual({ point: 0, lo: 0, hi: 0 });
    }
  });

  it("a change is minus the reverse change, with its ends swapped", () => {
    const after = golden.pairs[0];
    const moved = slotsOf(after?.after ?? []);
    const forward = changeBetween(base, moved, table, league);
    const backward = changeBetween(moved, base, table, league);
    for (const r of RATINGS) {
      expect(backward[r].point).toBe(-forward[r].point);
      expect(backward[r].lo).toBeCloseTo(-forward[r].hi, 9);
      expect(backward[r].hi).toBeCloseTo(-forward[r].lo, 9);
    }
  });

  it("a constant added to the level moves ortg and drtg, and leaves net unchanged", () => {
    const shifted: League = { ...league, level: league.level + 5 };
    const before = projectTeam(base, table, league);
    const after = projectTeam(base, table, shifted);
    expect(after.ortg.point - before.ortg.point).toBeCloseTo(5, 9);
    expect(after.drtg.point - before.drtg.point).toBeCloseTo(5, 9);
    expect(after.net.point).toBeCloseTo(before.net.point, 9);
    expect(after.net.lo).toBeCloseTo(before.net.lo, 9);
    expect(after.net.hi).toBeCloseTo(before.net.hi, 9);
  });

  it("lists the unrated players of a roster", () => {
    expect(unratedOf(base.map((s) => s.playerId), table)).toEqual([215]);
  });
});

describe("slot checks", () => {
  const valid = (): Slot[] => [
    { playerId: 201, minutes: 48 },
    { playerId: 202, minutes: 48 },
    { playerId: 205, minutes: 48 },
    { playerId: 207, minutes: 48 },
    { playerId: 209, minutes: 48 },
  ];

  it("accepts a roster of five with 240 minutes", () => {
    expect(slotsProblem(valid(), table)).toBeNull();
  });

  it("reports an unknown player first", () => {
    const slots = [...valid().slice(0, 4), { playerId: 999, minutes: 48 }, { playerId: 999, minutes: 0 }];
    expect(slotsProblem(slots, table)).toEqual({ kind: "unknown_player", playerId: 999 });
  });

  it("reports a player listed twice", () => {
    const slots = [...valid().slice(0, 4), { playerId: 201, minutes: 48 }];
    expect(slotsProblem(slots, table)).toEqual({ kind: "duplicate_player", playerId: 201 });
  });

  it.each([
    ["not finite", Number.NaN],
    ["below 0", -1],
    ["above 48", 48.5],
  ])("reports minutes that are %s", (_, minutes) => {
    const slots = valid();
    slots[0] = { playerId: 201, minutes };
    expect(slotsProblem(slots, table)).toEqual({ kind: "minutes_player", playerId: 201, minutes });
  });

  it("reports fewer than five players with minutes", () => {
    const slots = [...valid().slice(0, 4), { playerId: 209, minutes: 0 }];
    expect(slotsProblem(slots, table)).toEqual({ kind: "too_few_players", count: 4 });
  });

  it("allows a total within 0.05 of 240 and reports one outside", () => {
    const inside = valid();
    inside[0] = { playerId: 201, minutes: 47.96 };
    expect(slotsProblem(inside, table)).toBeNull();
    const outside = valid();
    outside[0] = { playerId: 201, minutes: 47.9 };
    expect(slotsProblem(outside, table)).toEqual({ kind: "minutes_total", total: 239.9 });
  });

  it("the projection and the change refuse a slot list with a problem", () => {
    const bad = valid().slice(0, 4);
    expect(() => projectTeam(bad, table, league)).toThrow(RangeError);
    expect(() => changeBetween(bad, valid(), table, league)).toThrow(RangeError);
  });
});

describe("boundary checks on the table and the league", () => {
  it("refuses a league whose draw arrays do not match the draw count", () => {
    const short: League = { ...league, dBarDraws: league.dBarDraws.slice(1) };
    expect(() => projectTeam(teamSlots(1), table, short)).toThrow(RangeError);
  });

  it("refuses a rated player whose draw column is outside the draws", () => {
    const players2 = new Map(table.players);
    players2.set(201, { ...(players.get(201) as Player), draw: 99 });
    expect(() => projectTeam(teamSlots(1), { players: players2, draws }, league)).toThrow(RangeError);
  });

  it("refuses a player the table does not know", () => {
    expect(() => playerImpact(4242, table, league)).toThrow(RangeError);
    expect(() => unratedOf([4242], table)).toThrow(RangeError);
  });
});

/** Five draw columns of zeros: a flat table of five rated players. */
const ZERO_COLUMNS: number[][] = [0, 1, 2, 3, 4].map(() => [0, 0, 0, 0, 0]);

/** Five rated players, each on 48 minutes, with the given draws. Point effects are zero. */
function miniTable(offence: number[][], defence: number[][], draws: number): RatingTable {
  const players = new Map<number, Player>(
    offence.map((_, k) => [
      301 + k,
      { id: 301 + k, name: "", pos: null, lastSeason: "", teams: [], draw: k, o: 0, d: 0, poss: null, usg: null, shot: null },
    ]),
  );
  return {
    players,
    draws: {
      draws,
      offence: offence.map((c) => Float64Array.from(c)),
      defence: defence.map((c) => Float64Array.from(c)),
    },
  };
}

const FIVE_SLOTS: Slot[] = [301, 302, 303, 304, 305].map((playerId) => ({ playerId, minutes: 48 }));

/** A league with level 100, no home term, zero means and zero spreads: the draws are the answer. */
function flatLeague(over: Partial<League> = {}): League {
  const zeros = { ortg: 0, drtg: 0, net: 0 };
  return {
    ...league,
    level: 100,
    home: 0,
    oBar: 0,
    dBar: 0,
    oBarDraws: [0, 0, 0, 0, 0],
    dBarDraws: [0, 0, 0, 0, 0],
    noiseSd: zeros,
    missSd: zeros,
    changeMissSd: zeros,
    ...over,
  };
}

describe("non-finite inputs are refused", () => {
  it("a rated player with a non-finite point effect is refused by the projection and the impact", () => {
    const bad = new Map(table.players);
    bad.set(201, { ...(players.get(201) as Player), o: Number.NaN });
    const broken: RatingTable = { players: bad, draws };
    expect(() => projectTeam(teamSlots(1), broken, league)).toThrow(RangeError);
    expect(() => playerImpact(201, broken, league)).toThrow(RangeError);
  });

  it("a NaN draw is refused when the range is a plain percentile (sd 0), not read as a range", () => {
    const offence = [[0, Number.NaN, 2, 3, 4], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]];
    const zeros = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]];
    expect(() => projectTeam(FIVE_SLOTS, miniTable(offence, zeros, 5), flatLeague())).toThrow(RangeError);
  });

  it("a non-finite usage curve coefficient or knot is refused, not turned into NaN", () => {
    const nanCoef: UsageCurve = { basis: "linear", center: 0.2, scale: 0.05, knots: [], coef: [Number.NaN] };
    expect(() => usageGain(nanCoef, 0.2)).toThrow(RangeError);
    const five = [0.2, 0.2, 0.2, 0.2, 0.2].map((usg) => ({ usg, shot: 0.2 }));
    expect(() => usageOfFive(nanCoef, five)).toThrow(RangeError);
    const infKnot: UsageCurve = {
      basis: "spline",
      center: 0.2,
      scale: 0.05,
      knots: [-1, Number.POSITIVE_INFINITY, 1, 2, 3],
      coef: [0, 0, 0, 0],
    };
    expect(() => usageGain(infKnot, 0.2)).toThrow(RangeError);
  });
});

describe("a team range with no spread is the plain percentile of its draws", () => {
  it("zero noise and miss give the 2.5 and 97.5 percentiles of the draws, linearly interpolated", () => {
    // Player 301 alone moves the offence: ortg draws are 100, 101, ..., 104 and drtg stays 100.
    const offence = [[0, 1, 2, 3, 4], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]];
    const zeros = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]];
    const ratings = projectTeam(FIVE_SLOTS, miniTable(offence, zeros, 5), flatLeague());
    // n = 5: position 0.1 and 3.9 of the sorted draws, so 100.1 and 103.9 for ortg.
    expect(ratings.ortg.point).toBeCloseTo(100, 12);
    expect(ratings.ortg.lo).toBeCloseTo(100.1, 9);
    expect(ratings.ortg.hi).toBeCloseTo(103.9, 9);
    expect(ratings.net.lo).toBeCloseTo(0.1, 9);
    expect(ratings.net.hi).toBeCloseTo(3.9, 9);
    expect(ratings.drtg).toEqual({ point: 100, lo: 100, hi: 100 });
  });
});

describe("each guard refuses its own break", () => {
  it("a negative sd is refused", () => {
    const bad = flatLeague({ missSd: { ortg: -1, drtg: 0, net: 0 } });
    expect(() => projectTeam(FIVE_SLOTS, miniTable(ZERO_COLUMNS, ZERO_COLUMNS, 5), bad)).toThrow(/must not be negative/);
  });

  it("a draw column of the wrong length is refused", () => {
    const offence = [[0, 0, 0, 0], ...ZERO_COLUMNS.slice(1)];
    expect(() => projectTeam(FIVE_SLOTS, miniTable(offence, ZERO_COLUMNS, 5), flatLeague())).toThrow(/wrong length/);
  });

  it("a non-finite league value is refused", () => {
    expect(() => projectTeam(FIVE_SLOTS, miniTable(ZERO_COLUMNS, ZERO_COLUMNS, 5), flatLeague({ oBar: Number.NaN }))).toThrow(/not a finite number/);
  });

  it("zero total usage is refused", () => {
    const curve: UsageCurve = { basis: "linear", center: 0.2, scale: 0.05, knots: [], coef: [0.5] };
    const none = [0, 0, 0, 0, 0].map((usg) => ({ usg, shot: 0.2 }));
    expect(() => usageOfFive(curve, none)).toThrow(/no usage/);
  });

  it("a negative usage is refused", () => {
    const curve: UsageCurve = { basis: "linear", center: 0.2, scale: 0.05, knots: [], coef: [0.5] };
    const five = [-0.1, 0.2, 0.2, 0.2, 0.2].map((usg) => ({ usg, shot: 0.2 }));
    expect(() => usageOfFive(curve, five)).toThrow(/not negative/);
  });

  it("a duplicate is reported before a minutes problem on another player", () => {
    const slots: Slot[] = [
      { playerId: 201, minutes: -1 },
      { playerId: 202, minutes: 48 },
      { playerId: 202, minutes: 48 },
      { playerId: 205, minutes: 48 },
      { playerId: 207, minutes: 48 },
    ];
    expect(slotsProblem(slots, table)).toEqual({ kind: "duplicate_player", playerId: 202 });
  });
});

describe("the sum order is fixed by player id", () => {
  it("a shuffled roster gives bit-identical ratings where the order of adding changes the sum", () => {
    // Players 301 and 303 cancel at 1e16 and player 302 adds 1: the sum is 0 when 301 and 303 meet
    // first, and 1 when 302 is added before them. Sorted by id, 301 + 302 + 303 gives 0 every time.
    const offence = [[1e16], [1], [-1e16], [0], [0]].map((c) => [c[0] ?? 0, c[0] ?? 0, c[0] ?? 0, c[0] ?? 0, c[0] ?? 0]);
    const zeros = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]];
    const t = miniTable(offence, zeros, 5);
    const sorted = projectTeam(FIVE_SLOTS, t, flatLeague({ noiseSd: { ortg: 1, drtg: 1, net: 1 } }));
    const shuffled = [FIVE_SLOTS[2], FIVE_SLOTS[0], FIVE_SLOTS[4], FIVE_SLOTS[1], FIVE_SLOTS[3]].filter(
      (s): s is Slot => s !== undefined,
    );
    expect(projectTeam(shuffled, t, flatLeague({ noiseSd: { ortg: 1, drtg: 1, net: 1 } }))).toEqual(sorted);
  });
});

describe("the minutes total tolerance is 0.05", () => {
  const withSixth = (extra: number): Slot[] => [
    ...[201, 202, 205, 207, 209].map((playerId) => ({ playerId, minutes: 48 })),
    { playerId: 211, minutes: extra },
  ];
  const withFirstAt = (minutes: number): Slot[] =>
    [201, 202, 205, 207, 209].map((playerId, i) => ({ playerId, minutes: i === 0 ? minutes : 48 }));

  it.each([
    ["0.04 under", withFirstAt(47.96)],
    ["0.049 under", withFirstAt(47.951)],
    ["0.04 over", withSixth(0.04)],
    ["0.049 over", withSixth(0.049)],
  ])("accepts a total off by %s", (_, slots) => {
    expect(slotsProblem(slots, table)).toBeNull();
  });

  it.each([
    ["0.051 over", withSixth(0.051)],
    ["0.09 under", withFirstAt(47.91)],
    ["0.1 under", withFirstAt(47.9)],
    ["0.09 over", withSixth(0.09)],
  ])("refuses a total off by %s", (_, slots) => {
    expect(slotsProblem(slots, table)?.kind).toBe("minutes_total");
  });
});

describe("an unrated player adds nothing to the point either", () => {
  it("an unrated player with point values in the table still contributes zero", () => {
    const withValues = new Map(table.players);
    withValues.set(215, { ...(players.get(215) as Player), o: 5, d: 5 });
    const roster = teamSlots(1);
    expect(projectTeam(roster, { players: withValues, draws }, league)).toEqual(
      projectTeam(roster, table, league),
    );
  });
});
