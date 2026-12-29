/**
 * Era translation: a player's per-36 rate moved from one league to another, and the three-point
 * skill moved on the logit scale. A port of simnba.era_regression (EraRegression.predict) and
 * simnba.three_point (translate_interval). The fitted coefficients come from the exported files;
 * nothing here is tuned.
 */
import { ERA_ENV, ERA_STATS } from "@/lib/data/types";
import type { EraIndex, EraModel, EraSeason, EraStat } from "@/lib/data/types";
import type { EraAnswer, Estimate } from "@/lib/results/types";

/** simnba.era_translate.MINUTES_UNIT: the minutes term of the variance is 1000 / minutes. */
const MINUTES_UNIT = 1000;
/** norm.ppf(0.975) as simnba.three_point._Z95 computes it. */
const Z95 = 1.959963984540054;
/** The minutes the model's rates are written per: a rate per 36 minutes. */
const RATE_MINUTES = 36;
/** Environment features in ERA_ENV order. */
const ENV_COUNT = ERA_ENV.length;

/** One league: the stat's average per 36 minutes and the environment values in ERA_ENV order. */
export interface LeagueState {
  readonly mean: number;
  readonly env: readonly number[];
}

/** A translated rate, or a three-point percentage, with its two ends. */
type Posterior = { readonly median: number; readonly lo: number; readonly hi: number };

/** The league state of one season of one stat. Throws RangeError for an unknown season. */
export function leagueState(index: EraIndex, stat: EraStat, season: string): LeagueState {
  const i = seasonIndex(index, season);
  return {
    mean: atIndex(index.means[stat], i, `league mean of ${stat}`),
    env: atIndex(index.env, i, "environment"),
  };
}

/**
 * The league distance of one translation: the root mean square of the four standardised
 * environment changes and the mean change over its sd, as simnba.era_regression._league_change.
 * It is the variance's `distance` term.
 */
export function leagueDistance(model: EraModel, source: LeagueState, target: LeagueState): number {
  return leagueChange(model, source, target).distance;
}

/**
 * Translate a per-36 rate from the source league to the target league, for a player with
 * `minutes` in both (as EraRegression.predict). Returns the point and its 95% ends; the point is
 * never below 0 and the ends bracket it. Throws RangeError on bad input.
 */
export function translateRate(
  model: EraModel,
  rate: number,
  minutes: number,
  source: LeagueState,
  target: LeagueState,
): Estimate {
  checkRate(rate);
  checkMinutes(minutes);
  const { dz, distance } = leagueChange(model, source, target);
  const rel = rate / source.mean - 1;
  const d = target.mean - source.mean;

  let change = model.shift * d + model.stretch * rel * d;
  for (let k = 0; k < ENV_COUNT; k++) {
    change += model.env[k]! * dz[k]! + model.envRel[k]! * rel * dz[k]!;
  }
  const point = Math.max(0, rate + change);

  const h = MINUTES_UNIT / minutes + MINUTES_UNIT / minutes;
  const v = model.variance;
  const variance = v.const + v.distance * distance + v.invMinutes * h + v.pointSq * point * point;
  if (!(variance >= 0)) throw new RangeError("the fitted variance is negative at this point");
  const sigma = Math.sqrt(variance);
  const centre = model.intercept + model.slope * point;
  const lo = Math.min(point, Math.max(0, centre + model.qLo * sigma));
  const hi = Math.max(point, centre + model.qHi * sigma);
  assertFinite([point, lo, hi]);
  return { point, lo, hi };
}

/**
 * Translate a three-point posterior from the source season to the target season on the logit
 * scale, with skill drift of variance `driftVar` (simnba.three_point.translate_interval). The
 * point is the median moved by the intercept difference; the ends widen in quadrature by
 * Z95 * sqrt(driftVar) on the logit scale. Throws RangeError on bad input.
 */
export function translateThree(
  posterior: Posterior,
  aSource: number,
  aTarget: number,
  driftVar: number,
): Estimate {
  if (!Number.isFinite(driftVar) || driftVar < 0) {
    throw new RangeError(`drift variance must be a finite non-negative number, got ${driftVar}`);
  }
  for (const p of [posterior.lo, posterior.median, posterior.hi]) {
    if (!(p > 0 && p < 1)) throw new RangeError(`posterior ends must lie in (0, 1), got ${p}`);
  }
  if (!Number.isFinite(aSource) || !Number.isFinite(aTarget)) {
    throw new RangeError("three-point intercepts must be finite");
  }
  const shift = aTarget - aSource;
  const m = logit(posterior.median) + shift;
  const low = logit(posterior.lo) + shift;
  const high = logit(posterior.hi) + shift;
  const s = Z95 * Math.sqrt(driftVar);
  // A shift of 0 leaves the median exactly as recorded, as translate_pct does.
  const point = shift === 0 ? posterior.median : expit(m);
  const lo = expit(m - Math.hypot(m - low, s));
  const hi = expit(m + Math.hypot(high - m, s));
  assertFinite([point, lo, hi]);
  return { point, lo, hi };
}

/**
 * The Era machine rows of one player in one season, translated to `target`: the eleven stats in
 * ERA_STATS order, then fg3_pct. Returns null when the player is not in the season.
 *
 * `then` is the rate as recorded: 36 * total / minutes. The file does not hold the makes over
 * attempts, so for fg3_pct `then` is the shrunk posterior median the file recorded. A stat with
 * no record or no minutes has `then`, `translated` and `aboveReal` empty. `aboveReal` compares the
 * upper end with the target season's actual maximum; no maximum gives false.
 */
export function translateSeason(
  row: EraSeason,
  playerId: number,
  target: string,
  index: EraIndex,
): EraAnswer["rows"] | null {
  const k = row.ids.indexOf(playerId);
  if (k < 0) return null;
  const s = seasonIndex(index, row.season);
  const t = seasonIndex(index, target);
  const stats = ERA_STATS.map((stat) => statRow(row, k, stat, target, t, index));
  return [...stats, threeRow(row, k, s, t, index)];
}

/**
 * The player's minutes per game in the season: the season minutes over the games with minutes.
 * The rates of translateSeason are per 36 minutes; this is the minutes they are scaled to. Throws
 * RangeError for a player the season file does not hold.
 */
export function seasonMinutesPerGame(row: EraSeason, playerId: number): number {
  const k = row.ids.indexOf(playerId);
  if (k < 0) throw new RangeError(`player ${playerId} is not in the ${row.season} season file`);
  return atIndex(row.gameMinutes, k, "season minutes") / atIndex(row.games, k, "games");
}

/**
 * The Era machine rows scaled from per 36 minutes to per game at `minutesPerGame`: each count
 * stat's `then`, moved point and both ends are multiplied by minutesPerGame / 36. The 3-point
 * percentage is kept as it is, and so is `aboveReal`, which was judged per 36 against the per-36
 * maxima. Nulls stay null. Throws RangeError unless minutesPerGame is finite and above 0.
 */
export function scaleRowsToMinutes(
  rows: EraAnswer["rows"],
  minutesPerGame: number,
): EraAnswer["rows"] {
  if (!Number.isFinite(minutesPerGame) || minutesPerGame <= 0) {
    throw new RangeError(`minutes per game must be a finite number above 0, got ${minutesPerGame}`);
  }
  // 36 is the unit the rates are written in, not a weight: a rate per 36 times minutes over 36.
  const factor = minutesPerGame / RATE_MINUTES;
  return rows.map((row) => {
    if (row.stat === "fg3_pct") return row;
    return {
      ...row,
      then: row.then === null ? null : row.then * factor,
      translated:
        row.translated === null
          ? null
          : {
              point: row.translated.point * factor,
              lo: row.translated.lo * factor,
              hi: row.translated.hi * factor,
            },
    };
  });
}

function statRow(
  row: EraSeason,
  k: number,
  stat: EraStat,
  target: string,
  t: number,
  index: EraIndex,
): EraAnswer["rows"][number] {
  const total = recorded(row.total[stat], k);
  const minutes = recorded(row.minutes[stat], k);
  if (total === null || minutes === null || minutes <= 0) {
    return { stat, then: null, translated: null, aboveReal: false };
  }
  const then = (36 * total) / minutes;
  const model = index.models[stat];
  if (model === undefined) throw new RangeError(`no era model for ${stat}`);
  const translated = translateRate(
    model,
    then,
    minutes,
    leagueState(index, stat, row.season),
    leagueState(index, stat, target),
  );
  const actualMax = recorded(index.actualMax[stat], t);
  return {
    stat,
    then,
    translated,
    aboveReal: actualMax !== null && translated.hi > actualMax,
  };
}

function threeRow(
  row: EraSeason,
  k: number,
  s: number,
  t: number,
  index: EraIndex,
): EraAnswer["rows"][number] {
  const record = atIndex(row.three, k, "three-point record");
  if (record === null) return { stat: "fg3_pct", then: null, translated: null, aboveReal: false };
  const then = record.median;
  const aSource = recorded(index.three.intercept, s);
  const aTarget = recorded(index.three.intercept, t);
  if (aSource === null || aTarget === null) {
    return { stat: "fg3_pct", then, translated: null, aboveReal: false };
  }
  const distanceRow = atIndex(index.three.distance, s, "three distance row");
  const distance = atIndex(distanceRow, t, "three distance");
  const translated = translateThree(record, aSource, aTarget, index.three.drift * distance);
  return { stat: "fg3_pct", then, translated, aboveReal: false };
}

/** The environment change dZ (one per ENV feature) and the league distance D. */
function leagueChange(
  model: EraModel,
  source: LeagueState,
  target: LeagueState,
): { dz: number[]; distance: number } {
  checkModel(model);
  checkLeague(source);
  checkLeague(target);
  const dz = ERA_ENV.map((_, k) => (target.env[k]! - source.env[k]!) / model.envSd[k]!);
  const d = target.mean - source.mean;
  const sumSquares = dz.reduce((acc, x) => acc + x * x, 0) + (d / model.meanSd) ** 2;
  const distance = Math.sqrt(sumSquares / (ENV_COUNT + 1));
  return { dz, distance };
}

/** The model's coefficient lists must match the environment; a sd of 0 or NaN would divide by it. */
function checkModel(model: EraModel): void {
  for (const [name, values] of [
    ["env", model.env],
    ["envRel", model.envRel],
    ["envSd", model.envSd],
  ] as const) {
    if (values.length !== ENV_COUNT) {
      throw new RangeError(`era model field ${name} must have ${ENV_COUNT} values`);
    }
  }
  if (!model.envSd.every((sd) => sd > 0)) throw new RangeError("environment sds must be positive");
  if (!(Number.isFinite(model.meanSd) && model.meanSd > 0)) {
    throw new RangeError(`the mean sd must be positive and finite, got ${model.meanSd}`);
  }
}

function checkLeague(league: LeagueState): void {
  if (league.env.length !== ENV_COUNT) {
    throw new RangeError(`environment must have ${ENV_COUNT} values, got ${league.env.length}`);
  }
  if (![league.mean, ...league.env].every((v) => Number.isFinite(v))) {
    throw new RangeError("league values must be finite");
  }
  if (league.mean <= 0) {
    throw new RangeError(`league average must be positive, got ${league.mean}`);
  }
}

function checkRate(rate: number): void {
  if (!Number.isFinite(rate) || rate < 0) {
    throw new RangeError(`rate must be a finite non-negative number, got ${rate}`);
  }
}

function checkMinutes(minutes: number): void {
  if (!Number.isFinite(minutes) || minutes <= 0) {
    throw new RangeError(`minutes must be a finite number above 0, got ${minutes}`);
  }
}

function seasonIndex(index: EraIndex, season: string): number {
  const i = index.seasons.indexOf(season);
  if (i < 0) throw new RangeError(`unknown season ${season}`);
  return i;
}

/** A value recorded for this row: null when the stat is absent from the file or not recorded. */
function recorded(values: readonly (number | null)[] | undefined, k: number): number | null {
  if (values === undefined) return null;
  return atIndex(values, k, "recorded value");
}

/** Element k of an array, or RangeError when the array is too short: a data error, never a default. */
function atIndex<T>(values: readonly T[] | undefined, k: number, what: string): T {
  const value = values?.[k];
  if (value === undefined) throw new RangeError(`${what} has no entry ${k}`);
  return value;
}

function logit(p: number): number {
  return Math.log(p / (1 - p));
}

function expit(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function assertFinite(values: readonly number[]): void {
  if (!values.every((v) => Number.isFinite(v))) {
    throw new RangeError("the translation produced a value that is not finite");
  }
}
