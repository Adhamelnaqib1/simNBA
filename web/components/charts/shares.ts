/**
 * How a home win share is written, and the away share beside it. The away share is 100 minus the
 * shown home share, so the two always add to 100. A share that is not exactly 0 or 1 never reads
 * 0% or 100%: it reads "under 1%" or "over 99%".
 */

/** The shown home and away shares for a home win share between 0 and 1. */
export function homeAwayShares(home: number): { home: string; away: string } {
  if (home <= 0) return { home: "0%", away: "100%" };
  if (home >= 1) return { home: "100%", away: "0%" };
  const shown = Math.round(home * 100);
  if (shown === 0) return { home: "under 1%", away: "over 99%" };
  if (shown === 100) return { home: "over 99%", away: "under 1%" };
  return { home: `${shown}%`, away: `${100 - shown}%` };
}
