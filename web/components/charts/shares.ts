/**
 * How a home win share is written, and the away share beside it. The away share is 100 minus the
 * shown home share, so the two always add to 100. The wording of a share that is not exactly 0 or
 * 1 comes from `sharePercent`, the one rule for shares on the site.
 */
import { sharePercent } from "@/components/ui/format";

/** The shown home and away shares for a home win share between 0 and 1. */
export function homeAwayShares(home: number): { home: string; away: string } {
  const shown = Math.round(home * 100);
  if (shown <= 0 || shown >= 100) {
    return { home: sharePercent(home), away: sharePercent(1 - home) };
  }
  return { home: `${shown}%`, away: `${100 - shown}%` };
}
