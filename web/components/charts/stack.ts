/**
 * Places every value of a dot field on the same scale as the axis, the band and the estimate line.
 *
 * The plot is split into columns, one dot wide with a gap. A value's dot stands in the column
 * nearest its true place, so it is never more than half a column from where it belongs, and it is
 * never moved sideways into another value's column. Dots stack up their column from the baseline.
 * When the tallest stack would pass the top of the plot, the dots shrink (radius and gap together)
 * until it fits, so the layout never throws and never leaves the plot.
 */
import type { Estimate } from "@/lib/results/types";
import { linearScale } from "@/components/charts/scale";

/** Space kept clear at each end of the plot, so a dot at the edge is not cut off. */
export const PLOT_INSET = 4;

/** Each shrink step keeps this share of the size. */
const SHRINK = 0.9;
/** The dots never shrink below this radius; the layout always fits well before it. */
const MIN_SCALE = 0.15;

export interface StackOptions {
  /** Plot width and height in pixels. */
  readonly width: number;
  readonly height: number;
  /** The largest dot radius and gap wanted; both shrink if the field does not fit. */
  readonly radius: number;
  readonly gap: number;
}

export interface PlacedDot {
  /** Position of the value in the array that was stacked. */
  readonly index: number;
  readonly x: number;
  readonly y: number;
}

export interface StackLayout {
  /** The radius and gap the dots were drawn with. */
  readonly radius: number;
  readonly gap: number;
  /** Distance between two neighbouring columns, in pixels. */
  readonly cell: number;
  readonly dots: readonly PlacedDot[];
}

/** Places each value; `dots` keeps the order of `values` in `index`. */
export function stackDots(
  values: readonly number[],
  domain: readonly [number, number],
  options: StackOptions,
): StackLayout {
  let scale = 1;
  for (;;) {
    const layout = tryLayout(values, domain, options, scale);
    if (layout !== null || scale <= MIN_SCALE) return layout ?? fallback(values, domain, options);
    scale *= SHRINK;
  }
}

/** The layout at one size, or null when a column would need more rows than the plot has. */
function tryLayout(
  values: readonly number[],
  domain: readonly [number, number],
  options: StackOptions,
  scale: number,
): StackLayout | null {
  const { width, height } = options;
  const radius = options.radius * scale;
  const gap = options.gap * scale;
  const pitch = 2 * radius + gap;
  const usable = width - 2 * PLOT_INSET;
  const columns = Math.max(1, Math.floor(usable / pitch) + 1);
  const cell = columns > 1 ? usable / (columns - 1) : 0;
  const rows = Math.floor((height - 2 * radius) / pitch) + 1;
  const toColumn = linearScale(domain, [0, columns - 1]);
  const filled = Array.from({ length: columns }, () => 0);
  const dots: PlacedDot[] = [];
  for (let index = 0; index < values.length; index += 1) {
    const column = Math.min(columns - 1, Math.max(0, Math.round(toColumn(values[index] ?? 0))));
    const row = (filled[column] ?? 0) + 1;
    if (row > rows) return null;
    filled[column] = row;
    dots.push({
      index,
      x: columns > 1 ? PLOT_INSET + column * cell : width / 2,
      y: height - radius - (row - 1) * pitch,
    });
  }
  return { radius, gap, cell, dots };
}

/**
 * The smallest layout, used only if even the smallest dots could not fit. Dots then share the
 * top row of their column; this is never reached with the sizes the charts use.
 */
function fallback(
  values: readonly number[],
  domain: readonly [number, number],
  options: StackOptions,
): StackLayout {
  const radius = options.radius * MIN_SCALE;
  const gap = options.gap * MIN_SCALE;
  const { width, height } = options;
  const usable = width - 2 * PLOT_INSET;
  const columns = Math.max(1, Math.floor(usable / (2 * radius + gap)) + 1);
  const cell = columns > 1 ? usable / (columns - 1) : 0;
  const toColumn = linearScale(domain, [0, columns - 1]);
  const dots = values.map((value, index) => {
    const column = Math.min(columns - 1, Math.max(0, Math.round(toColumn(value))));
    return { index, x: columns > 1 ? PLOT_INSET + column * cell : width / 2, y: height - radius };
  });
  return { radius, gap, cell, dots };
}

/** True when a value lies inside a likely range, both ends included. */
export function isInside(value: number, range: Estimate): boolean {
  return value >= range.lo && value <= range.hi;
}

/** How many values fall inside a likely range, both ends included. */
export function insideRange(values: readonly number[], range: Estimate): number {
  return values.filter((value) => isInside(value, range)).length;
}
