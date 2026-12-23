import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { EraIndex, EraModel, EraSeason, EraStat, FitFile } from "@/lib/data/types";
import { ERA_STATS } from "@/lib/data/types";
import {
  leagueDistance,
  leagueState,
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

describe("translateSeason", () => {
  const season = ERA.seasons[0] ?? "";
  const target = ERA.seasons[ERA.seasons.length - 1] ?? "";
  const threeOf = (median: number): EraSeason["three"][number] => ({
    median,
    lo: median - 0.05,
    hi: median + 0.05,
    attempts: 300,
  });
  const row = (over: Partial<EraSeason>): EraSeason => ({
    season,
    ids: [7, 8],
    names: ["A", "B"],
    total: { pts: [500, 100] },
    minutes: { pts: [1000, 200] },
    three: [threeOf(0.35), null],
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

  it("aboveReal is true when the upper end passes the target season's actual maximum", () => {
    const base = indexFrom(
      ERA,
      ERA.seasons.map(() => 0.2),
    );
    const tIdx = ERA.seasons.indexOf(target);
    const withMax = (max: number | null): EraIndex => ({
      ...base,
      actualMax: { ...base.actualMax, pts: base.seasons.map((_, i) => (i === tIdx ? max : null)) },
    });
    const low = translateSeason(row({}), 7, target, withMax(0.01));
    expect(low?.find((r) => r.stat === "pts")?.aboveReal).toBe(true);
    const none = translateSeason(row({}), 7, target, withMax(null));
    expect(none?.find((r) => r.stat === "pts")?.aboveReal).toBe(false);
  });

  it("translating a season to itself gives back the recorded rate", () => {
    const rows = translateSeason(row({}), 7, season, INDEX);
    const pts = rows?.find((r) => r.stat === "pts");
    expectClose(pts?.translated?.point ?? Number.NaN, 18);
  });

  it("throws RangeError for an unknown target season", () => {
    expect(() => translateSeason(row({}), 7, "1900-01", INDEX)).toThrow(RangeError);
  });
});

describe("fitFactors", () => {
  // Two roles, two axes on side o, one on side d. Player 1 has role shares [0.6, 0.4]; team 7
  // has o axes [2, 1] and d axes [0.5]. For pts (side o), the terms are (role 0, axis 0) and
  // (role 1, axis 0), so the weights p*axis are [0.6*2, 0.4*2] = [1.2, 0.8] and beta = [0.1, -0.2].
  // Point: exp(0.1*1.2 - 0.2*0.8) = exp(-0.04). Draws give linear predictors -0.04, 0.08, 0.04
  // (draw 2 is [0.2, -0.2]: 0.24 - 0.16 = 0.08; draw 3 is [0.1, -0.1]: 0.12 - 0.08 = 0.04).
  // Factors sorted: exp(-0.04), exp(0.04), exp(0.08).
  // numpy percentile, linear: 2.5 is at position 0.05 of 2, 97.5 at 1.95.
  //   lo = exp(-0.04) + 0.05 * (exp(0.04) - exp(-0.04))
  //   hi = exp(0.04) + 0.95 * (exp(0.08) - exp(0.04))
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
        ],
        beta: [0.1, -0.2],
        draws: [
          [0.1, -0.2],
          [0.2, -0.2],
          [0.1, -0.1],
        ],
      },
    ],
    teams: [{ teamId: 7, o: [2, 1], d: [0.5] }],
    players: [{ playerId: 1, season: "2025-26", teamId: 7, roles: [0.6, 0.4] }],
  };

  it("gives the hand-worked point and range for a small case", () => {
    const stats = fitFactors(FIT, 1, 7);
    const pts = stats?.[0];
    expect(stats).toHaveLength(1);
    expect(pts?.stat).toBe("pts");
    expect(pts?.side).toBe("o");
    const em04 = Math.exp(-0.04);
    const e04 = Math.exp(0.04);
    const e08 = Math.exp(0.08);
    expectClose(pts?.factor.point ?? Number.NaN, em04);
    expectClose(pts?.factor.lo ?? Number.NaN, em04 + 0.05 * (e04 - em04));
    expectClose(pts?.factor.hi ?? Number.NaN, e04 + 0.95 * (e08 - e04));
  });

  it("betas of 0 give factor 1 with both ends 1", () => {
    const flat: FitFile = {
      ...FIT,
      stats: [
        {
          ...FIT.stats[0]!,
          beta: [0, 0],
          draws: [
            [0, 0],
            [0, 0],
            [0, 0],
          ],
        },
      ],
    };
    const factor = fitFactors(flat, 1, 7)?.[0]?.factor;
    expect(factor).toEqual({ point: 1, lo: 1, hi: 1 });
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
});
