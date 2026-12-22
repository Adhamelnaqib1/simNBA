/**
 * Places every value of a dot field so no two dots touch and every dot stays inside the plot.
 *
 * Dots sit on a grid of cells one dot-and-gap wide. A dot takes the lowest free cell in its own
 * column; when that column is full it takes the nearest column to either side that has room. So
 * a dense spot spreads sideways a few cells instead of growing past the top of the plot. The dot
 * is drawn at its cell, so its position is right to within a cell, and the read-out gives the
 * exact value.
 */
import type { Estimate } from "@/lib/results/types";
import { linearScale } from "@/components/charts/scale";

export interface StackOptions {
  /** Plot width and height in pixels. */
  readonly width: number;
  readonly height: number;
  readonly radius: number;
  /** Clear space between two dots, in pixels. */
  readonly gap: number;
}

export interface PlacedDot {
  /** Position of the value in the array that was stacked. */
  readonly index: number;
  readonly x: number;
  readonly y: number;
}

/** Places each value; the result keeps the order of `values` in `index`. */
export function stackDots(
  values: readonly number[],
  domain: readonly [number, number],
  options: StackOptions,
): PlacedDot[] {
  const { width, height, radius, gap } = options;
  const cell = 2 * radius + gap;
  const columns = Math.floor((width - 2 * radius) / cell) + 1;
  const rows = Math.floor((height - 2 * radius) / cell) + 1;
  const toColumn = linearScale(domain, [0, columns - 1]);
  const filled = Array.from({ length: columns }, () => 0);

  return values.map((value, index) => {
    const target = clamp(Math.round(toColumn(value)), 0, columns - 1);
    const column = nearestWithRoom(filled, target, rows);
    filled[column] = (filled[column] ?? 0) + 1;
    return {
      index,
      x: radius + column * cell,
      y: height - radius - (filled[column] ?? 1) * cell + cell,
    };
  });
}

/** The column nearest to `target` that still has a free row, the left side first on a tie. */
function nearestWithRoom(filled: readonly number[], target: number, rows: number): number {
  for (let distance = 0; distance < filled.length; distance += 1) {
    for (const column of [target - distance, target + distance]) {
      if (column >= 0 && column < filled.length && (filled[column] ?? 0) < rows) return column;
    }
  }
  throw new RangeError("The plot has no room left for another dot");
}

function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

/** True when a value lies inside a likely range, both ends included. */
export function isInside(value: number, range: Estimate): boolean {
  return value >= range.lo && value <= range.hi;
}

/** How many values fall inside a likely range, both ends included. */
export function insideRange(values: readonly number[], range: Estimate): number {
  return values.filter((value) => isInside(value, range)).length;
}
