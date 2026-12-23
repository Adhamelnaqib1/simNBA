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
