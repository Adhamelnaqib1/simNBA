/**
 * Standard normal cdf and quantile function, to double precision in the tails too.
 *
 * cdf: for |z| < 3 the power series Phi(z) = 1/2 + phi(z) * sum_n z^(2n+1) / (2n+1)!! (Abramowitz
 * and Stegun 26.2.10); for larger |z| the Mills ratio from Laplace's continued fraction, so the
 * relative error stays near machine precision where the value is tiny. The series sum has no
 * cancellation, but for |z| < 3 the tail value is 1/2 - phi * series, a subtraction from 1/2 that
 * loses at most about 1e-13 relative at |z| = 3, well inside the 1e-9 the golden grid holds to.
 *
 * ppf: Acklam's rational approximation (relative error about 1.2e-9), refined by two Halley steps
 * on the cdf above, which takes it to double precision. The upper half is computed from 1 - p,
 * which is exact for p in [0.5, 1], so p near 1 keeps its tail digits.
 */

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);
const SERIES_LIMIT = 3;
const CONTINUED_FRACTION_MAX_TERMS = 2000;
const CONTINUED_FRACTION_EPS = 1e-16;
const TINY = 1e-300;
const SERIES_MAX_TERMS = 500;
const HALLEY_STEPS = 2;

// Acklam's coefficients for the inverse cdf, highest power first (central region and lower tail).
const ACKLAM_CENTRAL_NUM = [
  -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2,
  -3.066479806614716e1, 2.506628277459239,
];
const ACKLAM_CENTRAL_DEN = [
  -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1,
  -1.328068155288572e1, 1,
];
const ACKLAM_TAIL_NUM = [
  -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734,
  4.374664141464968, 2.938163982698783,
];
const ACKLAM_TAIL_DEN = [
  7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416, 1,
];
const ACKLAM_TAIL_LIMIT = 0.02425;

function density(z: number): number {
  return INV_SQRT_2PI * Math.exp(-0.5 * z * z);
}

/** sum_n x^(2n+1) / (2n+1)!! for x >= 0: every term is positive, so the sum has no cancellation. */
function oddSeries(x: number): number {
  const x2 = x * x;
  let term = x;
  let sum = x;
  for (let n = 1; n < SERIES_MAX_TERMS; n++) {
    term *= x2 / (2 * n + 1);
    sum += term;
    if (term <= sum * 1e-17) break;
  }
  return sum;
}

/**
 * Laplace's continued fraction for the Mills ratio, 1 - Phi(x) = phi(x) / (x + 1/(x + 2/(x + ...)))
 * for x >= 3, evaluated by the modified Lentz method: it stops when the terms stop changing the
 * value, so the far tails (which converge in a few terms) cost little during root finding.
 */
function upperTail(x: number): number {
  let f = TINY;
  let c = f;
  let d = 0;
  for (let j = 1; j <= CONTINUED_FRACTION_MAX_TERMS; j++) {
    const a = j === 1 ? 1 : j - 1;
    d = 1 / (x + a * d || TINY);
    c = x + a / (c || TINY);
    const delta = c * d;
    f *= delta;
    if (Math.abs(delta - 1) < CONTINUED_FRACTION_EPS) break;
  }
  return density(x) * f;
}

/** P(Z <= -x) for x >= 0, in the form that keeps relative accuracy on the far side. */
function lowerTail(x: number): number {
  if (x < SERIES_LIMIT) return 0.5 - density(x) * oddSeries(x);
  return upperTail(x);
}

/** Standard normal cumulative distribution function. Infinite arguments give 0 and 1. */
export function normalCdf(z: number): number {
  if (Number.isNaN(z)) throw new RangeError("normalCdf: z is NaN");
  if (z === Number.POSITIVE_INFINITY) return 1;
  if (z === Number.NEGATIVE_INFINITY) return 0;
  if (z < 0) return lowerTail(-z);
  return 1 - lowerTail(z);
}

/** Polynomial with the given coefficients, highest power first, by Horner's rule. */
function horner(coefficients: readonly number[], x: number): number {
  return coefficients.reduce((acc, c) => acc * x + c, 0);
}

/** Acklam's rational start for p in (0, 0.5]. */
function acklamStart(p: number): number {
  if (p < ACKLAM_TAIL_LIMIT) {
    const q = Math.sqrt(-2 * Math.log(p));
    return horner(ACKLAM_TAIL_NUM, q) / horner(ACKLAM_TAIL_DEN, q);
  }
  const q = p - 0.5;
  const r = q * q;
  return (horner(ACKLAM_CENTRAL_NUM, r) * q) / horner(ACKLAM_CENTRAL_DEN, r);
}

/** Inverse of ``normalCdf`` for p in (0, 0.5]: Acklam's start, then Halley steps on the cdf. */
function lowerQuantile(p: number): number {
  let x = acklamStart(p);
  for (let step = 0; step < HALLEY_STEPS; step++) {
    const u = (normalCdf(x) - p) / density(x);
    x -= u / (1 + (x * u) / 2);
  }
  return x;
}

/** Standard normal quantile: the z with Phi(z) = p, for p strictly between 0 and 1. */
export function normalPpf(p: number): number {
  if (!(p > 0 && p < 1)) throw new RangeError(`normalPpf: p must be in (0, 1), got ${p}`);
  if (p > 0.5) return -lowerQuantile(1 - p);
  return lowerQuantile(p);
}
