import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { EraIndex, EraModel, EraSeason, EraStat, FitFile } from "@/lib/data/types";
import type { EraAnswer } from "@/lib/results/types";
import { ERA_STATS } from "@/lib/data/types";
import {
  leagueDistance,
  leagueState,
  scaleRowsToMinutes,
  seasonMinutesPerGame,
  translateRate,
  translateSeason,
  translateThree,
} from "@/lib/model/era";
import { fitFactors } from "@/lib/model/fit";

/** Golden files are written by src/simnba/app_golden.py; the shapes below follow that generator. */
interface EraGolden {
  seasons: string[];
  /** The stats the golden file has models for (currently pts and dreb). */
  stats: EraStat[];
  models: Partial<Record<EraStat, EraModel>>;
  means: Partial<Record<EraStat, number[]>>;
  env: number[][];
  cases: {
    label: string;
    stat: EraStat;
    source: string;
    target: string;
    rate: number;
    minutes: number;
    distance: number;
    point: number;
    lo: number;
    hi: number;
  }[];
}

interface ThreeGolden {
  cases: {
    median: number;
    lo: number;
    hi: number;
    aSource: number;
    aTarget: number;
    driftVar: number;
    expected: { point: number; lo: number; hi: number };
  }[];
}

function readGolden<T>(file: string): T {
  const path = fileURLToPath(new URL(`../golden/${file}`, import.meta.url));
  return JSON.parse(readFileSync(path, "utf8")) as T;
}

const ERA = readGolden<EraGolden>("era.json");
const THREE = readGolden<ThreeGolden>("three.json");

/** Builds the era index the golden file describes. Three-point and actual-maximum fields are not
 * in that file, so they are filled with values the era tests set explicitly. */
function indexFrom(g: EraGolden, intercept: (number | null)[]): EraIndex {
  const n = g.seasons.length;
  const actualMax = {} as Record<EraStat, (number | null)[]>;
  for (const stat of ERA_STATS) actualMax[stat] = Array.from({ length: n }, () => null);
  // The index holds every stat; the golden file has only the stats in g.stats, and no test reads
  // a stat outside them.
  const models = {} as Record<EraStat, EraModel>;
  const means = {} as Record<EraStat, number[]>;
  for (const stat of g.stats) {
    models[stat] = goldenModel(stat);
    means[stat] = g.means[stat] ?? [];
  }
  return {
    seasons: g.seasons,
    eras: [],
    models,
    means,
    env: g.env,
    actualMax,
    three: {
      intercept,
      drift: 0.01,
      distance: Array.from({ length: n }, () => Array.from({ length: n }, () => 0)),
    },
  };
}

function goldenModel(stat: EraStat): EraModel {
  const model = ERA.models[stat];
  if (model === undefined) throw new Error(`the golden file has no model for ${stat}`);
  return model;
}

const INDEX = indexFrom(
  ERA,
  ERA.seasons.map(() => 0.2),
);

/** Relative tolerance 1e-9, absolute 1e-9 near zero, as the brief's accuracy limit. */
function expectClose(actual: number, expected: number): void {
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(1e-9 * Math.max(1, Math.abs(expected)));
}

/** A copy of a model whose league change does nothing: point = rate, interval only moves with D. */
function flatModel(model: EraModel): EraModel {
  const zeros = model.env.map(() => 0);
  return { ...model, shift: 0, stretch: 0, env: zeros, envRel: zeros };
}

describe("translateRate against the golden era file", () => {
  for (const c of ERA.cases) {
    it(`${c.stat}, ${c.label}: point, ends and distance match`, () => {
      const model = goldenModel(c.stat);
      const source = leagueState(INDEX, c.stat, c.source);
      const target = leagueState(INDEX, c.stat, c.target);
      const est = translateRate(model, c.rate, c.minutes, source, target);
      expectClose(est.point, c.point);
      expectClose(est.lo, c.lo);
      expectClose(est.hi, c.hi);
      expectClose(leagueDistance(model, source, target), c.distance);
    });
  }
});

describe("translateRate properties", () => {
  it("the same season translated to itself gives the rate", () => {
    for (const stat of ERA.stats) {
      const season = ERA.seasons[0] ?? "";
      const ls = leagueState(INDEX, stat, season);
      const rate = 0.5 * ls.mean;
      expectClose(translateRate(goldenModel(stat), rate, 800, ls, ls).point, rate);
    }
  });

  it("the point is never below 0 and lo <= point <= hi with lo >= 0", () => {
    for (const stat of ERA.stats) {
      for (const source of ERA.seasons) {
        for (const target of ERA.seasons) {
          const src = leagueState(INDEX, stat, source);
          const tgt = leagueState(INDEX, stat, target);
          for (const rate of [0, 0.1, 1, 5, 20]) {
            const est = translateRate(goldenModel(stat), rate, 900, src, tgt);
            expect(est.point).toBeGreaterThanOrEqual(0);
            expect(est.lo).toBeGreaterThanOrEqual(0);
            expect(est.lo).toBeLessThanOrEqual(est.point);
            expect(est.point).toBeLessThanOrEqual(est.hi);
          }
        }
      }
    }
  });

  it("the range widens with the league distance", () => {
    const model = flatModel(goldenModel("pts"));
    const season = ERA.seasons[0] ?? "";
    const src = leagueState(INDEX, "pts", season);
    const others = ERA.seasons
      .filter((s) => s !== season)
      .map((s) => ({ s, d: leagueDistance(model, src, leagueState(INDEX, "pts", s)) }))
      .sort((a, b) => a.d - b.d);
    const near = others[0];
    const far = others[others.length - 1];
    if (!near || !far) throw new Error("golden file needs at least three seasons");
    expect(far.d).toBeGreaterThan(near.d);
    const width = (target: string): number => {
      const est = translateRate(model, 15, 900, src, leagueState(INDEX, "pts", target));
      return est.hi - est.lo;
    };
    expect(width(far.s)).toBeGreaterThan(width(near.s));
  });

  it("the range widens as the minutes fall", () => {
    const model = flatModel(goldenModel("pts"));
    const src = leagueState(INDEX, "pts", ERA.seasons[0] ?? "");
    const tgt = leagueState(INDEX, "pts", ERA.seasons[ERA.seasons.length - 1] ?? "");
    const width = (minutes: number): number => {
      const est = translateRate(model, 15, minutes, src, tgt);
      return est.hi - est.lo;
    };
    expect(width(300)).toBeGreaterThan(width(3000));
  });

  it("throws RangeError on bad input rather than returning NaN", () => {
    const model = goldenModel("pts");
    const ls = leagueState(INDEX, "pts", ERA.seasons[0] ?? "");
    expect(() => translateRate(model, 10, 0, ls, ls)).toThrow(RangeError);
    expect(() => translateRate(model, 10, -5, ls, ls)).toThrow(RangeError);
    expect(() => translateRate(model, 10, Number.NaN, ls, ls)).toThrow(RangeError);
    expect(() => translateRate(model, -1, 900, ls, ls)).toThrow(RangeError);
    expect(() => translateRate(model, Number.POSITIVE_INFINITY, 900, ls, ls)).toThrow(RangeError);
    expect(() =>
      translateRate(model, 10, 900, { mean: ls.mean, env: ls.env.slice(0, 3) }, ls),
    ).toThrow(RangeError);
  });

  it("leagueState throws RangeError for an unknown season", () => {
    expect(() => leagueState(INDEX, "pts", "1900-01")).toThrow(RangeError);
  });
});

describe("translateThree", () => {
  for (const c of THREE.cases) {
    it(`matches translate_interval for median ${c.median}, drift ${c.driftVar}`, () => {
      const est = translateThree(
        { median: c.median, lo: c.lo, hi: c.hi },
        c.aSource,
        c.aTarget,
        c.driftVar,
      );
      expectClose(est.point, c.expected.point);
      expectClose(est.lo, c.expected.lo);
      expectClose(est.hi, c.expected.hi);
    });
  }

  it("the same season gives the median back exactly, with the posterior ends", () => {
    const est = translateThree({ median: 0.35, lo: 0.28, hi: 0.42 }, 0.3, 0.3, 0);
    expect(est.point).toBe(0.35);
    expectClose(est.lo, 0.28);
    expectClose(est.hi, 0.42);
  });

  it("throws RangeError on a negative drift variance or an end outside (0, 1)", () => {
    expect(() => translateThree({ median: 0.35, lo: 0.28, hi: 0.42 }, 0, 0.1, -0.01)).toThrow(
      RangeError,
    );
    expect(() => translateThree({ median: 0, lo: 0, hi: 0.4 }, 0, 0.1, 0)).toThrow(RangeError);
    expect(() => translateThree({ median: 1, lo: 0.2, hi: 1 }, 0, 0.1, 0)).toThrow(RangeError);
  });
});

describe("guards on the era inputs and model", () => {
  const ls = leagueState(INDEX, "pts", ERA.seasons[0] ?? "");
  const other = leagueState(INDEX, "pts", ERA.seasons[1] ?? "");
  const posterior = { median: 0.35, lo: 0.28, hi: 0.42 };

  it("rejects a league value that is not finite", () => {
    const nanMean = { mean: Number.NaN, env: ls.env };
    expect(() => translateRate(goldenModel("pts"), 10, 900, nanMean, other)).toThrow(
      /league values must be finite/,
    );
    const nanEnv = { mean: ls.mean, env: [...ls.env.slice(0, 3), Number.NaN] };
    expect(() => translateRate(goldenModel("pts"), 10, 900, nanEnv, other)).toThrow(
      /league values must be finite/,
    );
  });

  it("rejects a league average that is not above 0", () => {
    const zeroMean = { mean: 0, env: ls.env };
    expect(() => translateRate(goldenModel("pts"), 10, 900, zeroMean, other)).toThrow(
      /league average must be positive/,
    );
  });

  it("rejects a fitted variance that is negative", () => {
    const model = {
      ...goldenModel("pts"),
      variance: { const: -1e6, distance: 0, invMinutes: 0, pointSq: 0 },
    };
    expect(() => translateRate(model, 10, 900, ls, other)).toThrow(/variance/);
  });

  it("rejects a three-point intercept that is not finite", () => {
    expect(() => translateThree(posterior, Number.NaN, 0.1, 0)).toThrow(/intercepts must be finite/);
    expect(() => translateThree(posterior, 0.1, Number.POSITIVE_INFINITY, 0)).toThrow(
      /intercepts must be finite/,
    );
  });

  it("rejects a zero or non-finite environment sd and a zero mean sd", () => {
    const base = goldenModel("pts");
    const zeroEnvSd = { ...base, envSd: [0, ...base.envSd.slice(1)] };
    expect(() => leagueDistance(zeroEnvSd, ls, other)).toThrow(/environment sds must be positive/);
    const nanEnvSd = { ...base, envSd: [Number.NaN, ...base.envSd.slice(1)] };
    expect(() => leagueDistance(nanEnvSd, ls, other)).toThrow(/environment sds must be positive/);
    expect(() => leagueDistance({ ...base, meanSd: 0 }, ls, other)).toThrow(/mean sd/);
  });

  it("rejects an envRel with the wrong number of coefficients, by name", () => {
    const base = goldenModel("pts");
    const shortRel = { ...base, envRel: base.envRel.slice(0, 2) };
    expect(() => translateRate(shortRel, 10, 900, ls, other)).toThrow(/envRel/);
  });
});

/** The index with a distinct three-point intercept per season and asymmetric, non-zero distances. */
const WIRED_INTERCEPT = ERA.seasons.map((_, i) => 0.2 + 0.1 * i);
const WIRED: EraIndex = {
  ...indexFrom(ERA, WIRED_INTERCEPT),
  three: {
    intercept: WIRED_INTERCEPT,
    drift: 0.04,
    distance: ERA.seasons.map((_, i) => ERA.seasons.map((_, j) => 0.5 + i + 3 * j)),
  },
};

function withActualMax(index: EraIndex, stat: EraStat, season: string, max: number): EraIndex {
  const i = index.seasons.indexOf(season);
  const column = index.seasons.map((_, k) => (k === i ? max : null));
  return { ...index, actualMax: { ...index.actualMax, [stat]: column } };
}

describe("translateSeason", () => {
  const season = ERA.seasons[0] ?? "";
  const target = ERA.seasons[ERA.seasons.length - 1] ?? "";
  const threeOf = (median: number): EraSeason["three"][number] => ({
    median,
    lo: median - 0.05,
    hi: median + 0.05,
    attempts: 300,
  });
  // Player 7: pts 500 in 1000 minutes (then 18). Player 8: pts 150 in 200 minutes (then 27).
  const row = (over: Partial<EraSeason>): EraSeason => ({
    season,
    ids: [7, 8],
    names: ["A", "B"],
    games: [50, 10],
    gameMinutes: [1000, 200],
    total: { pts: [500, 150] },
    minutes: { pts: [1000, 200] },
    three: [threeOf(0.35), threeOf(0.45)],
    ...over,
  });

  it("returns null when the player is not in the season", () => {
    expect(translateSeason(row({}), 99, target, INDEX)).toBeNull();
  });

  it("gives the eleven stats in order, then fg3_pct, with the recorded rate as then", () => {
    const rows = translateSeason(row({}), 7, target, INDEX);
    if (rows === null) throw new Error("player 7 is in the season");
    expect(rows.map((r) => r.stat)).toEqual([...ERA_STATS, "fg3_pct"]);
    const pts = rows[0];
    expect(pts?.then).toBe(18);
    expect(pts?.translated).not.toBeNull();
  });

  it("a stat not recorded, or with no minutes, has then, translated and aboveReal empty", () => {
    const rows = translateSeason(row({ minutes: { pts: [0, 200] } }), 7, target, INDEX);
    if (rows === null) throw new Error("player 7 is in the season");
    const pts = rows.find((r) => r.stat === "pts");
    expect(pts).toEqual({ stat: "pts", then: null, translated: null, aboveReal: false });
    const fga = rows.find((r) => r.stat === "fga");
    expect(fga).toEqual({ stat: "fga", then: null, translated: null, aboveReal: false });
  });

  it("fg3_pct: then is the posterior median; no intercept gives translated null", () => {
    const rows = translateSeason(row({}), 7, target, INDEX);
    if (rows === null) throw new Error("player 7 is in the season");
    const fg3 = rows.find((r) => r.stat === "fg3_pct");
    expect(fg3?.then).toBe(0.35);
    expect(fg3?.translated).not.toBeNull();
    expect(fg3?.aboveReal).toBe(false);

    const noIntercept = indexFrom(
      ERA,
      ERA.seasons.map(() => null),
    );
    const bare = translateSeason(row({}), 7, target, noIntercept);
    expect(bare?.find((r) => r.stat === "fg3_pct")).toEqual({
      stat: "fg3_pct",
      then: 0.35,
      translated: null,
      aboveReal: false,
    });
  });

  it("fg3_pct with no three-point record has then and translated null", () => {
    const rows = translateSeason(row({ three: [null, null] }), 7, target, INDEX);
    expect(rows?.find((r) => r.stat === "fg3_pct")).toEqual({
      stat: "fg3_pct",
      then: null,
      translated: null,
      aboveReal: false,
    });
  });

  it("translating a season to itself gives back the recorded rate", () => {
    const rows = translateSeason(row({}), 7, season, INDEX);
    const pts = rows?.find((r) => r.stat === "pts");
    expectClose(pts?.translated?.point ?? Number.NaN, 18);
  });

  it("throws RangeError for an unknown target season", () => {
    expect(() => translateSeason(row({}), 7, "1900-01", INDEX)).toThrow(RangeError);
  });

  it("player 8's pts row holds its own totals, from the source league to the target league", () => {
    const rows = translateSeason(row({}), 8, target, WIRED);
    const expected = translateRate(
      goldenModel("pts"),
      27,
      200,
      leagueState(WIRED, "pts", season),
      leagueState(WIRED, "pts", target),
    );
    expect(rows?.find((r) => r.stat === "pts")).toEqual({
      stat: "pts",
      then: 27,
      translated: expected,
      aboveReal: false,
    });
  });

  it("aboveReal is true when the upper end passes the actual maximum, false above it", () => {
    const expected = translateRate(
      goldenModel("pts"),
      27,
      200,
      leagueState(WIRED, "pts", season),
      leagueState(WIRED, "pts", target),
    );
    const between = (expected.point + expected.hi) / 2;
    const under = translateSeason(row({}), 8, target, withActualMax(WIRED, "pts", target, between));
    expect(under?.find((r) => r.stat === "pts")?.aboveReal).toBe(true);
    const above = translateSeason(
      row({}),
      8,
      target,
      withActualMax(WIRED, "pts", target, expected.hi + 1),
    );
    expect(above?.find((r) => r.stat === "pts")?.aboveReal).toBe(false);
  });

  it("player 8's three-point row uses player 8's record, the two intercepts and the drift", () => {
    const pairs: [string, string][] = [
      [ERA.seasons[0] ?? "", ERA.seasons[2] ?? ""],
      [ERA.seasons[1] ?? "", ERA.seasons[3] ?? ""],
    ];
    for (const [source, tgt] of pairs) {
      const si = WIRED.seasons.indexOf(source);
      const ti = WIRED.seasons.indexOf(tgt);
      const distance = WIRED.three.distance[si]?.[ti] ?? Number.NaN;
      const expected = translateThree(
        { median: 0.45, lo: 0.45 - 0.05, hi: 0.45 + 0.05 },
        WIRED_INTERCEPT[si] ?? Number.NaN,
        WIRED_INTERCEPT[ti] ?? Number.NaN,
        WIRED.three.drift * distance,
      );
      const rows = translateSeason(row({ season: source }), 8, tgt, WIRED);
      expect(rows?.find((r) => r.stat === "fg3_pct")).toEqual({
        stat: "fg3_pct",
        then: 0.45,
        translated: expected,
        aboveReal: false,
      });
    }
  });
});

describe("fitFactors", () => {
  // Two roles, two axes on side o, one on side d. Team 7: o axes [2, 1], d axes [0.5].
  // Player 1 has role shares [0.6, 0.4]; player 2 has [0.1, 0.9]; player 3 has [1, 0].
  // For pts (side o) the terms are (role 0, axis 0), (role 1, axis 0), (role 0, axis 1), so the
  // weights p*axis for player 1 are [0.6*2, 0.4*2, 0.6*1] = [1.2, 0.8, 0.6], beta = [0.1, -0.2, 0.3].
  // Point: 0.1*1.2 - 0.2*0.8 + 0.3*0.6 = 0.14. Draws give linear predictors 0.14, 0.26, 0.22
  // (draw 2 is [0.2, -0.2, 0.3]: 0.24 - 0.16 + 0.18 = 0.26; draw 3 is [0.1, -0.1, 0.3]:
  // 0.12 - 0.08 + 0.18 = 0.22). Factors sorted: exp(0.14), exp(0.22), exp(0.26).
  // numpy percentile, linear: 2.5 is at position 0.05 of 2, 97.5 at 1.95.
  //   lo = exp(0.14) + 0.05 * (exp(0.22) - exp(0.14))
  //   hi = exp(0.22) + 0.95 * (exp(0.26) - exp(0.22))
  const FIT: FitFile = {
    season: "2025-26",
    roles: ["r0", "r1"],
    axes: { o: ["a0", "a1"], d: ["b0"] },
    stats: [
      {
        stat: "pts",
        side: "o",
        terms: [
          { role: 0, axis: 0 },
          { role: 1, axis: 0 },
          { role: 0, axis: 1 },
        ],
        beta: [0.1, -0.2, 0.3],
        draws: [
          [0.1, -0.2, 0.3],
          [0.2, -0.2, 0.3],
          [0.1, -0.1, 0.3],
        ],
      },
    ],
    teams: [{ teamId: 7, o: [2, 1], d: [0.5] }],
    players: [
      { playerId: 1, season: "2025-26", teamId: 7, roles: [0.6, 0.4] },
      { playerId: 2, season: "2025-26", teamId: 7, roles: [0.1, 0.9] },
      { playerId: 3, season: "2025-26", teamId: 7, roles: [1, 0] },
    ],
  };

  it("gives the hand-worked point and range for a small case", () => {
    const stats = fitFactors(FIT, 1, 7);
    const pts = stats?.[0];
    expect(stats).toHaveLength(1);
    expect(pts?.stat).toBe("pts");
    expect(pts?.side).toBe("o");
    const e14 = Math.exp(0.14);
    const e22 = Math.exp(0.22);
    const e26 = Math.exp(0.26);
    expectClose(pts?.factor.point ?? Number.NaN, e14);
    expectClose(pts?.factor.lo ?? Number.NaN, e14 + 0.05 * (e22 - e14));
    expectClose(pts?.factor.hi ?? Number.NaN, e22 + 0.95 * (e26 - e22));
  });

  it("uses the player's own role shares, not the first player's", () => {
    // Player 2: weights [0.1*2, 0.9*2, 0.1*1] = [0.2, 1.8, 0.1]; point 0.1*0.2 - 0.2*1.8 + 0.3*0.1
    // = -0.31. Draws: -0.31, -0.29, -0.13. Sorted: -0.31, -0.29, -0.13.
    const pts = fitFactors(FIT, 2, 7)?.[0];
    const e31 = Math.exp(-0.31);
    const e29 = Math.exp(-0.29);
    const e13 = Math.exp(-0.13);
    expectClose(pts?.factor.point ?? Number.NaN, e31);
    expectClose(pts?.factor.lo ?? Number.NaN, e31 + 0.05 * (e29 - e31));
    expectClose(pts?.factor.hi ?? Number.NaN, e29 + 0.95 * (e13 - e29));
  });

  it("sorts the draws as numbers, not as text", () => {
    // Player 3 weight is 1*2 = 2. Draws give factors exp(2.3) = 9.97 and exp(2.5) = 12.18: as
    // text "12.18" sorts before "9.97", so a text sort would put 12.18 first.
    const numeric: FitFile = {
      ...FIT,
      stats: [
        {
          stat: "dreb",
          side: "o",
          terms: [{ role: 0, axis: 0 }],
          beta: [1.15],
          draws: [[1.15], [1.25]],
        },
      ],
    };
    const dreb = fitFactors(numeric, 3, 7)?.[0];
    const e23 = Math.exp(2.3);
    const e25 = Math.exp(2.5);
    expectClose(dreb?.factor.lo ?? Number.NaN, e23 + 0.025 * (e25 - e23));
    expectClose(dreb?.factor.hi ?? Number.NaN, e23 + 0.975 * (e25 - e23));
  });

  it("uses the team's defence axes for a side d stat", () => {
    const dStat: FitFile = {
      ...FIT,
      stats: [
        {
          stat: "stl",
          side: "d",
          terms: [{ role: 0, axis: 0 }],
          beta: [0.5],
          draws: [[0.5], [0.5], [0.5]],
        },
      ],
    };
    // p_role0 * d_axis0 = 0.6 * 0.5 = 0.3, so the factor is exp(0.5 * 0.3) = exp(0.15).
    expectClose(fitFactors(dStat, 1, 7)?.[0]?.factor.point ?? Number.NaN, Math.exp(0.15));
  });

  it("betas of 0 give factor 1 with both ends 1", () => {
    const flat: FitFile = {
      ...FIT,
      stats: [
        {
          ...FIT.stats[0]!,
          beta: [0, 0, 0],
          draws: [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
          ],
        },
      ],
    };
    const factor = fitFactors(flat, 1, 7)?.[0]?.factor;
    expect(factor).toEqual({ point: 1, lo: 1, hi: 1 });
  });

  it("null when the player or the team is not in the file", () => {
    expect(fitFactors(FIT, 99, 7)).toBeNull();
    expect(fitFactors(FIT, 1, 99)).toBeNull();
  });

  it("throws RangeError when a draw or the role shares do not match the terms and roles", () => {
    const shortDraw: FitFile = {
      ...FIT,
      stats: [{ ...FIT.stats[0]!, draws: [[0.1], [0.2]] }],
    };
    expect(() => fitFactors(shortDraw, 1, 7)).toThrow(RangeError);
    const badRoles: FitFile = {
      ...FIT,
      players: [{ playerId: 1, season: "2025-26", teamId: 7, roles: [1] }],
    };
    expect(() => fitFactors(badRoles, 1, 7)).toThrow(RangeError);
  });

  it("throws RangeError when the betas do not match the terms", () => {
    const shortBeta: FitFile = { ...FIT, stats: [{ ...FIT.stats[0]!, beta: [0.1] }] };
    expect(() => fitFactors(shortBeta, 1, 7)).toThrow(RangeError);
  });

  it("throws RangeError when the team's axis count differs from the file's", () => {
    const longAxes: FitFile = { ...FIT, teams: [{ teamId: 7, o: [2, 1, 9], d: [0.5] }] };
    expect(() => fitFactors(longAxes, 1, 7)).toThrow(RangeError);
  });

  it("throws RangeError for a non-finite beta, point or draw factor, rather than a NaN", () => {
    const nanBeta: FitFile = {
      ...FIT,
      stats: [{ ...FIT.stats[0]!, beta: [Number.NaN, -0.2, 0.3] }],
    };
    expect(() => fitFactors(nanBeta, 1, 7)).toThrow(/not finite/);
    const infBeta: FitFile = {
      ...FIT,
      stats: [{ ...FIT.stats[0]!, beta: [Number.POSITIVE_INFINITY, -0.2, 0.3] }],
    };
    expect(() => fitFactors(infBeta, 1, 7)).toThrow(/not finite/);
    const nanDraw: FitFile = {
      ...FIT,
      stats: [{ ...FIT.stats[0]!, draws: [[0.1, -0.2, 0.3], [Number.NaN, -0.2, 0.3]] }],
    };
    expect(() => fitFactors(nanDraw, 1, 7)).toThrow(/not finite/);
  });

  it("throws RangeError when there are no bootstrap draws", () => {
    const noDraws: FitFile = { ...FIT, stats: [{ ...FIT.stats[0]!, draws: [] }] };
    expect(() => fitFactors(noDraws, 1, 7)).toThrow(RangeError);
  });
});

describe("scaleRowsToMinutes: per game at the player's own minutes", () => {
  // Stephen Curry 2023-24: 74 games, 2,420 minutes, 1,956 points.
  const CURRY_MINUTES_PER_GAME = 2420 / 74;
  const CURRY_PER_36 = (36 * 1956) / 2420;
  const rows: EraAnswer["rows"] = [
    { stat: "pts", then: CURRY_PER_36, translated: { point: 30, lo: 20, hi: 40 }, aboveReal: true },
    {
      stat: "fg3_pct",
      then: 0.4,
      translated: { point: 0.36, lo: 0.3, hi: 0.42 },
      aboveReal: false,
    },
    { stat: "stl", then: null, translated: null, aboveReal: false },
  ];

  it("moves Curry 2023-24's points from 29.10 per 36 to 26.43 per game", () => {
    const [pts] = scaleRowsToMinutes(rows, CURRY_MINUTES_PER_GAME);
    expect(CURRY_PER_36).toBeCloseTo(29.1, 2);
    expect(pts?.then).toBeCloseTo(26.43, 2);
  });

  it("scales the moved point and both ends of the range by minutes per game over 36", () => {
    const [pts] = scaleRowsToMinutes(rows, CURRY_MINUTES_PER_GAME);
    const factor = CURRY_MINUTES_PER_GAME / 36;
    expect(pts?.translated?.point).toBeCloseTo(30 * factor, 12);
    expect(pts?.translated?.lo).toBeCloseTo(20 * factor, 12);
    expect(pts?.translated?.hi).toBeCloseTo(40 * factor, 12);
  });

  it("leaves the three-point percentage, nulls and the above-real mark unchanged", () => {
    const scaled = scaleRowsToMinutes(rows, CURRY_MINUTES_PER_GAME);
    expect(scaled[0]?.aboveReal).toBe(true);
    expect(scaled[1]).toEqual(rows[1]);
    expect(scaled[2]).toEqual(rows[2]);
  });

  it("keeps every number when the player's minutes are 36 a game", () => {
    expect(scaleRowsToMinutes(rows, 36)).toEqual(rows);
  });

  it("does not change the rows it is given", () => {
    const before = structuredClone(rows);
    scaleRowsToMinutes(rows, CURRY_MINUTES_PER_GAME);
    expect(rows).toEqual(before);
  });

  it.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY])(
    "throws a RangeError for minutes per game of %s",
    (minutes) => {
      expect(() => scaleRowsToMinutes(rows, minutes)).toThrow(RangeError);
    },
  );
});

describe("seasonMinutesPerGame", () => {
  // Stephen Curry 2023-24 first, a second player second, so the position is not always the first.
  const season: EraSeason = {
    season: "2023-24",
    ids: [7, 201939],
    names: ["Other Player", "Stephen Curry"],
    games: [40, 74],
    gameMinutes: [1000, 2420],
    total: {},
    minutes: {},
    three: [null, null],
  };

  it("is the season minutes over the games with minutes, for the player's own position", () => {
    expect(seasonMinutesPerGame(season, 201939)).toBeCloseTo(2420 / 74, 12);
  });

  it("throws a RangeError for a player the season file does not hold", () => {
    expect(() => seasonMinutesPerGame(season, 999999)).toThrow(RangeError);
  });
});
