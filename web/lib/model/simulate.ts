import type { Slot, SimFile, UnitTable } from "@/lib/data/types";
import type { Rng } from "./rng";

/**
 * Possession-level game simulator, ported from `src/simnba/simulator.py` (`simulate_games`,
 * `tilt`, `_PointsTable`). Python is the truth: the formulas are kept as they are.
 *
 * Pure: no IO, no Date, no Math.random. Randomness comes from the seeded generator in ./rng.
 */

/** A points distribution over 0..MAX_POINTS points on one possession. */
export type Pi = readonly [number, number, number, number, number];

/** A possession scores 0..4 points (an and-one three, rarely a four-point play). */
export const MAX_POINTS = 4;
/** Mu grid for the tilted-CDF table: spacing about 1e-3, interpolation error about 1e-7. */
export const N_GRID = 4001;
/** The grid stops this far inside the open mu range; mu beyond it is clipped. */
export const GRID_MARGIN = 1e-3;
/** Bisection bracket for the tilt parameter, far beyond any reachable mean. */
const THETA_BOUND = 200;
/** 100 halvings resolve theta far below float precision. */
const BISECT_STEPS = 100;
/** Tolerance on sum(pi) = 1, as in the Python source. */
const PI_SUM_TOL = 1e-9;

/** Checks pi is five finite non-negative shares summing to 1; throws RangeError otherwise. */
export function checkPi(pi: readonly number[]): void {
  if (pi.length !== MAX_POINTS + 1) {
    throw new RangeError(`pi must have length ${MAX_POINTS + 1}, got ${pi.length}`);
  }
  if (pi.some((p) => !Number.isFinite(p) || p < 0)) {
    throw new RangeError("pi must be finite and non-negative");
  }
  const total = pi.reduce((a, b) => a + b, 0);
  if (Math.abs(total - 1) > PI_SUM_TOL) {
    throw new RangeError(`pi must sum to 1, got ${total}`);
  }
}

/** The tilted distribution p_k proportional to pi_k exp(theta k), computed stably in log space. */
function tiltedRow(logPi: readonly number[], theta: number): number[] {
  const logw = logPi.map((lp, k) => lp + theta * k);
  const top = Math.max(...logw);
  const w = logw.map((x) => Math.exp(x - top));
  const total = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / total);
}

function meanOf(p: readonly number[]): number {
  return p.reduce((acc, prob, k) => acc + k * prob, 0);
}

/**
 * Exponential tilt p_k proportional to pi_k exp(theta k), with sum_k k p_k = mu.
 *
 * The tilted mean rises with theta, so theta is found by bisection on [-200, 200]. theta = 0
 * when mu is the mean of pi. mu must lie in the open interval between the lowest and the highest
 * outcome with positive mass; otherwise the function throws RangeError.
 */
export function tilt(pi: readonly number[], mu: number): number[] {
  checkPi(pi);
  const support = pi.flatMap((p, k) => (p > 0 ? [k] : []));
  if (support.length < 2) throw new RangeError("pi needs at least two outcomes with positive mass");
  const loK = support[0] ?? 0;
  const hiK = support[support.length - 1] ?? MAX_POINTS;
  if (!(mu > loK && mu < hiK)) {
    throw new RangeError(`mu must lie in the open interval (${loK}, ${hiK}), got ${mu}`);
  }
  const logPi = pi.map((p) => Math.log(p));
  let lo = -THETA_BOUND;
  let hi = THETA_BOUND;
  for (let step = 0; step < BISECT_STEPS; step += 1) {
    const mid = 0.5 * (lo + hi);
    if (meanOf(tiltedRow(logPi, mid)) < mu) lo = mid;
    else hi = mid;
  }
  return tiltedRow(logPi, 0.5 * (lo + hi));
}

// ---------------------------------------------------------------- sampled fives

/** Five players are on the floor at any moment. */
const ON_COURT = 5;
/** Shares must sum to 5 within float noise only. */
const SHARE_SUM_TOL = 1e-9;
/** Slack for one interval fitting one point spacing (float noise). */
const LENGTH_TOL = 1e-12;
/** Keeps u + 4 below 5 in floating point, so every point lands in the roster. */
const U_MAX = 1 - 2 ** -40;
/** Lineup draws per side, as N_LINEUPS in app_lineups.py. */
export const SAMPLED_FIVES = 20_000;

/** One five-man unit: sorted player ids and how many possessions it was drawn for. */
export interface Lineup {
  readonly players: readonly number[];
  readonly weight: number;
}

/** One team's input for the simulator. `units` is null for a team whose roster was changed. */
export interface SimSide {
  readonly slots: readonly Slot[];
  readonly pace: number;
  readonly units: { o: UnitTable; d: UnitTable; players: readonly number[] } | null;
}

/** Whether a side's fives are drawn from its minutes or taken from its real units. */
export type FivesSource = "real" | "sampled";

function checkShares(shares: readonly number[]): void {
  if (shares.some((s) => !Number.isFinite(s) || s < 0 || s > 1)) {
    throw new RangeError("every share must be finite and lie in [0, 1]");
  }
  const positive = shares.filter((s) => s > 0).length;
  if (positive < ON_COURT) {
    throw new RangeError(`need at least ${ON_COURT} players with a positive share, got ${positive}`);
  }
  const total = shares.reduce((a, b) => a + b, 0);
  if (Math.abs(total - ON_COURT) > SHARE_SUM_TOL) {
    throw new RangeError(`shares must sum to ${ON_COURT}, got ${total}`);
  }
}

/** Fisher-Yates shuffle of 0..m-1: a fresh uniform order. */
function shuffledOrder(m: number, rng: Rng): number[] {
  const order = Array.from({ length: m }, (_, i) => i);
  for (let i = m - 1; i > 0; i -= 1) {
    const j = Math.floor(rng.next() * (i + 1));
    [order[i], order[j]] = [order[j] ?? 0, order[i] ?? 0];
  }
  return order;
}

/**
 * Draws `n` five-man units from on-court shares by systematic sampling.
 *
 * Each row shuffles the roster afresh, lays the players end to end on [0, 5) with lengths equal
 * to their shares, and picks the player under each of the points u, u+1, ..., u+4 for one uniform
 * u. Player i is in a row with probability exactly s_i, and a share of 1 is always in. Returns
 * positions into `shares` (not player ids), ascending within each row.
 */
export function sampleFives(shares: readonly number[], n: number, rng: Rng): number[][] {
  checkShares(shares);
  if (!Number.isInteger(n) || n < 1) throw new RangeError(`n must be a positive integer, got ${n}`);
  const m = shares.length;
  const gap = ON_COURT - shares.reduce((a, b) => a + b, 0);
  // The float gap goes to the smallest positive share, from its position onward, so the
  // intervals still cover [0, 5) exactly and that share's interval stays one point spacing long.
  let star = -1;
  for (let i = 0; i < m; i += 1) {
    const s = shares[i] ?? 0;
    if (s > 0 && (star < 0 || s < (shares[star] ?? 0))) star = i;
  }
  if ((shares[star] ?? 0) + gap > 1 + LENGTH_TOL) {
    throw new RangeError("the rounding gap cannot be absorbed: every positive share is near 1");
  }
  const rows: number[][] = [];
  for (let r = 0; r < n; r += 1) {
    const order = shuffledOrder(m, rng);
    const posStar = order.indexOf(star);
    const cum: number[] = [];
    let acc = 0;
    for (let j = 0; j < m; j += 1) {
      acc += shares[order[j] ?? 0] ?? 0;
      const withGap = acc + (j >= posStar ? gap : 0);
      cum.push(j === 0 ? withGap : Math.max(withGap, cum[j - 1] ?? withGap));
    }
    let lastPositive = m - 1;
    while (lastPositive > 0 && (shares[order[lastPositive] ?? 0] ?? 0) === 0) lastPositive -= 1;
    const u = Math.min(rng.next(), U_MAX);
    const five: number[] = [];
    for (let k = 0; k < ON_COURT; k += 1) {
      const point = u + k;
      let slot = 0;
      while (slot < m && (cum[slot] ?? Infinity) <= point) slot += 1;
      // A point past the last bound (float rounding at the top of [0, 5)) goes to the last
      // player with a positive share, never to a zero-share player.
      five.push(order[Math.min(slot, lastPositive)] ?? 0);
    }
    five.sort((a, b) => a - b);
    if (new Set(five).size !== ON_COURT) {
      throw new RangeError("sampled five repeats a player: the shares are too noisy");
    }
    rows.push(five);
  }
  return rows;
}

/**
 * Five-man units drawn from minutes (s_i = minutes / regulation minutes), aggregated to one row
 * per distinct five with its draw count as the weight. The weights add up to `n`.
 */
export function sampleLineups(
  slots: readonly Slot[],
  regulationMinutes: number,
  n: number,
  rng: Rng,
): Lineup[] {
  if (!Number.isFinite(regulationMinutes) || regulationMinutes <= 0) {
    throw new RangeError(`regulation minutes must be positive, got ${regulationMinutes}`);
  }
  if (new Set(slots.map((s) => s.playerId)).size !== slots.length) {
    throw new RangeError("a player appears twice in the roster");
  }
  const shares = slots.map((s) => s.minutes / regulationMinutes);
  const positions = sampleFives(shares, n, rng);
  const counts = new Map<string, Lineup>();
  for (const row of positions) {
    const players = row.map((pos) => slots[pos]?.playerId ?? NaN);
    const key = players.join(",");
    const seen = counts.get(key);
    counts.set(key, { players, weight: (seen?.weight ?? 0) + 1 });
  }
  return [...counts.values()];
}

/**
 * Decides where a side's fives come from. A changed team (no real units) is always sampled from
 * its minutes. An unchanged real team uses its real units unless the held-out check found the
 * sampled lineups at least as good ("sampled_ok"), in which case it is sampled too.
 */
export function fivesSource(side: SimSide, check: SimFile["lineupCheck"]): FivesSource {
  if (side.units === null) return "sampled";
  return check.verdict === "sampled_ok" ? "sampled" : "real";
}
