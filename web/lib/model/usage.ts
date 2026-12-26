/**
 * Usage-efficiency curve g and the usage rescale of a five-man unit.
 *
 * Port of `UsageCurve.predict` and `usage_adjustment` in src/simnba/usage_curve.py and
 * src/simnba/simulator.py. g is anchored so that g(center) = 0: each basis column is taken
 * relative to its value at z = 0, which is the anchor's z after standardising usage.
 */
import type { UsageCurve } from "@/lib/data/types";

const FIVE = 5;
const PERCENT = 100;

/** Basis columns of the curve at standardised usage z, before the anchor is subtracted. */
function basisColumns(curve: UsageCurve, z: number): number[] {
  if (curve.basis === "linear") return [z];
  if (curve.basis === "quadratic") return [z, z * z];
  // Natural cubic spline (Hastie, Tibshirani and Friedman, ESL 5.2.1): linear beyond the boundary
  // knots, so the last column of each d(k) is taken against the second-to-last knot.
  const knots = curve.knots;
  const last = knots[knots.length - 1] ?? 0;
  const d = (k: number): number => {
    const knot = knots[k] ?? 0;
    return (positivePart3(z - knot) - positivePart3(z - last)) / (last - knot);
  };
  const reference = d(knots.length - 2);
  const columns = [z];
  for (let k = 0; k < knots.length - 2; k++) columns.push(d(k) - reference);
  return columns;
}

function positivePart3(x: number): number {
  return x > 0 ? x * x * x : 0;
}

/** Refuses a curve whose basis, knots and coefficients do not fit together. */
function checkCurve(curve: UsageCurve): void {
  const expected =
    curve.basis === "linear" ? 1 : curve.basis === "quadratic" ? 2 : curve.knots.length - 1;
  if (curve.basis === "spline" && curve.knots.length < 3) {
    throw new RangeError("usage curve: a spline needs at least three knots");
  }
  if (curve.coef.length !== expected) {
    throw new RangeError(
      `usage curve: ${curve.basis} basis needs ${expected} coefficients, got ${curve.coef.length}`,
    );
  }
  if (!(Number.isFinite(curve.center) && Number.isFinite(curve.scale) && curve.scale > 0)) {
    throw new RangeError("usage curve: centre must be finite and scale positive");
  }
  if (!curve.coef.every(Number.isFinite) || !curve.knots.every(Number.isFinite)) {
    throw new RangeError("usage curve: coefficients and knots must be finite");
  }
}

/** g(u): the fitted efficiency change at usage u (a fraction), anchored at g(centre) = 0. */
export function usageGain(curve: UsageCurve, usage: number): number {
  checkCurve(curve);
  if (!Number.isFinite(usage)) throw new RangeError(`usageGain: usage is not finite (${usage})`);
  const z = (usage - curve.center) / curve.scale;
  const at = basisColumns(curve, z);
  const anchor = basisColumns(curve, 0);
  let total = 0;
  for (let j = 0; j < at.length; j++) {
    total += ((at[j] ?? 0) - (anchor[j] ?? 0)) * (curve.coef[j] ?? 0);
  }
  return total;
}

/**
 * The usage rescale of one five: total usage, and U = 100 * sum u'_i a_i 2 (g(u'_i) - g(u_i))
 * with u'_i = u_i / total. Each player's efficiency moves along the curve to his share of the
 * five's usage; a and u are the player's attempt share and usage fraction.
 *
 * Returns null when a player's usage or shot share is missing: nothing is imputed. Refuses a list
 * that is not five players, a negative or non-finite value, and a five with no usage at all.
 */
export function usageOfFive(
  curve: UsageCurve,
  five: readonly { usg: number | null; shot: number | null }[],
): { total: number; effect: number } | null {
  checkCurve(curve);
  if (five.length !== FIVE) throw new RangeError(`usageOfFive: needs five players, got ${five.length}`);
  if (five.some((p) => p.usg === null || p.shot === null)) return null;
  const usage = five.map((p) => p.usg ?? 0);
  const shot = five.map((p) => p.shot ?? 0);
  if (usage.some((u) => !(Number.isFinite(u) && u >= 0))) {
    throw new RangeError("usageOfFive: usage must be finite and not negative");
  }
  if (shot.some((a) => !Number.isFinite(a))) throw new RangeError("usageOfFive: shot share is not finite");
  const total = usage.reduce((sum, u) => sum + u, 0);
  if (!(total > 0)) throw new RangeError("usageOfFive: the five have no usage");
  let effect = 0;
  usage.forEach((u, i) => {
    const scaled = u / total;
    effect += scaled * (shot[i] ?? 0) * 2 * (usageGain(curve, scaled) - usageGain(curve, u));
  });
  return { total, effect: PERCENT * effect };
}
