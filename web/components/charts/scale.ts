/**
 * Linear scales and round axis ticks for the charts. Pure: the charts place their marks and
 * their HTML axis labels with the same numbers, so the two always line up.
 */

/** Maps a value in `domain` to a position in `range`. A flat domain sits in the range's middle. */
export function linearScale(
  domain: readonly [number, number],
  range: readonly [number, number],
): (value: number) => number {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  if (d1 === d0) {
    return () => (r0 + r1) / 2;
  }
  return (value) => r0 + ((value - d0) / (d1 - d0)) * (r1 - r0);
}

/** Two values closer than this share of their size differ only by float noise. */
const NOISE = 1e-9;

/** True when two values are one value but for float noise, such as 0.3 and 0.30000000000000004. */
function same(a: number, b: number): boolean {
  return a === b || Math.abs(a - b) < NOISE * Math.max(Math.abs(a), Math.abs(b));
}

/** The step from 1, 2 or 5 times a power of ten that is closest to `raw` on a log scale. */
function niceStep(raw: number): number {
  const power = 10 ** Math.floor(Math.log10(raw));
  const candidates = [1, 2, 5, 10].map((m) => m * power);
  let best = candidates[0] ?? power;
  for (const candidate of candidates) {
    if (Math.abs(Math.log(candidate / raw)) < Math.abs(Math.log(best / raw))) best = candidate;
  }
  return best;
}

/**
 * Round numbers from `lo` to `hi` at about `count` steps, both ends included. A domain without
 * spread has no step and gets one tick.
 */
export function niceTicks(domain: readonly [number, number], count: number): number[] {
  const [lo, hi] = domain;
  if (same(lo, hi)) return [lo];
  const step = niceStep((hi - lo) / count);
  const first = Math.ceil(lo / step - 1e-9);
  const last = Math.floor(hi / step + 1e-9);
  // The number of ticks is set before they are made, so no domain can make this run without end.
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toFixed(10)));
}

/** A domain that holds every value, ending on round numbers. */
export function niceDomain(values: readonly number[]): [number, number] {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const step = niceStep((same(min, max) ? 1 : max - min) / 5);
  return [Math.floor(min / step) * step, Math.ceil(max / step) * step];
}
