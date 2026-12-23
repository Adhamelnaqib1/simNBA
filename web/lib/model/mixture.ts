/**
 * The 2.5% and 97.5% points of an equal-weight mixture of normals that share one sd.
 *
 * Each draw b contributes N(means[b], sd^2) with weight 1/B. The cdf of the mixture is the mean of
 * the component cdfs, which is monotone, so its two points are found by bisection on the cdf.
 */
import { normalCdf } from "@/lib/model/normal";

/** Bounds are this many sds beyond the extreme means: the mixture mass there is below 1e-30. */
const BRACKET_SDS = 12;
const MAX_BISECTIONS = 200;
/** Absolute width at which the bisection stops: far below the 1e-6 the goldens are held to. */
const BISECTION_TOLERANCE = 1e-11;

/** Mixture cdf at x: the mean of the component cdfs. The means are summed in a fixed order. */
function mixtureCdf(sorted: Float64Array, sd: number, x: number): number {
  let total = 0;
  for (const mean of sorted) total += normalCdf((x - mean) / sd);
  return total / sorted.length;
}

/** The x where the mixture cdf reaches p, by bisection inside [lo, hi] to BISECTION_TOLERANCE. */
function quantile(sorted: Float64Array, sd: number, p: number, lo: number, hi: number): number {
  let low = lo;
  let high = hi;
  for (let step = 0; step < MAX_BISECTIONS && high - low > BISECTION_TOLERANCE; step++) {
    const mid = low + (high - low) / 2;
    if (mixtureCdf(sorted, sd, mid) < p) low = mid;
    else high = mid;
  }
  return low + (high - low) / 2;
}

/**
 * The 2.5% and 97.5% points of the equal mixture of N(mean_b, sd^2) over the means in `means`.
 *
 * The means are sorted in a copy first, so the answer does not depend on their order and the
 * input is left unchanged. Refuses an empty list, a non-finite mean and an sd that is not
 * positive and finite.
 */
export function mixtureEnds(means: Float64Array, sd: number): { lo: number; hi: number } {
  if (means.length === 0) throw new RangeError("mixtureEnds: needs at least one mean");
  if (!(Number.isFinite(sd) && sd > 0)) {
    throw new RangeError(`mixtureEnds: sd must be positive and finite, got ${sd}`);
  }
  const sorted = means.slice().sort();
  if (!sorted.every(Number.isFinite)) throw new RangeError("mixtureEnds: a mean is not finite");
  const bracketLo = (sorted[0] ?? 0) - BRACKET_SDS * sd;
  const bracketHi = (sorted[sorted.length - 1] ?? 0) + BRACKET_SDS * sd;
  return {
    lo: quantile(sorted, sd, 0.025, bracketLo, bracketHi),
    hi: quantile(sorted, sd, 0.975, bracketLo, bracketHi),
  };
}
