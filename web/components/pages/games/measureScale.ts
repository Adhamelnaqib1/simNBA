/**
 * One scale per measure for the trade result bars. Net rating has its own scale, with a line at
 * 0, and offence and defence share another, so the two teams' bars compare on the same ruler.
 * Each scale is fitted to its values with a little room at both ends. Pure, so it is unit tested.
 */

/** The room past the outermost value, as a share of the spread of the values. */
const ROOM = 0.1;

/** A domain that holds every value, with room at both ends. Empty or flat values get a usable span. */
function fit(values: readonly number[], always: readonly number[] = []): [number, number] {
  const all = [...values, ...always];
  if (all.length === 0) return [-1, 1];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  const room = hi > lo ? (hi - lo) * ROOM : Math.max(1, Math.abs(lo) * ROOM);
  return [lo - room, hi + room];
}

/**
 * The net scale always includes 0, so the line at zero is on it. The rating scale is shared by
 * offence and defence for both teams.
 */
export interface MeasureDomains {
  readonly net: [number, number];
  readonly rating: [number, number];
}

export function measureDomains(values: {
  readonly net: readonly number[];
  readonly rating: readonly number[];
}): MeasureDomains {
  return { net: fit(values.net, [0]), rating: fit(values.rating) };
}
