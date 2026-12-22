import { span } from "@/components/ui/format";
import sr from "@/components/ui/srOnly.module.css";
import type { Estimate } from "@/lib/results/types";

import styles from "./RangeMark.module.css";

export interface RangeMarkProps {
  /** The estimate and its likely range; null when there is no answer for this row. */
  readonly estimate: Estimate | null;
  /** The scale both ends are placed on. A column of marks shares one domain. */
  readonly domain: readonly [number, number];
  readonly format: (x: number) => string;
  /** A thin line across the bar, for example "no change". Not drawn outside the domain. */
  readonly reference?: number;
  /** "accent" is this team or player, "other" is the second team, "muted" is a neutral comparison. */
  readonly tone?: "accent" | "other" | "muted";
  /** The ends as text beside the mark. When off, the range is still read by screen readers. */
  readonly showEnds?: boolean;
  /** Said in words where there is no estimate. Never a 0. */
  readonly missingText?: string;
  /** On a phone the mark goes and the ends stay. */
  readonly compact?: boolean;
  /** What screen readers hear instead of the default "Likely at X, between A and B". */
  readonly srText?: string;
  /** The track takes the width of its container instead of a fixed width. */
  readonly fill?: boolean;
}

/** Where a value sits on the scale, as a percentage of the track, held inside the track. */
function at(value: number, [d0, d1]: readonly [number, number]): number {
  if (d1 === d0) return 50;
  const share = (value - d0) / (d1 - d0);
  return Math.min(100, Math.max(0, share * 100));
}

/**
 * A dot on a bar, over a thin reference line, with both ends written out as text. An end that
 * falls off the scale keeps its true value and gets a visible arrow, so the bar never lies.
 */
export function RangeMark({
  estimate,
  domain,
  format,
  reference,
  tone = "accent",
  showEnds = true,
  missingText = "no rating",
  compact = false,
  fill = false,
  srText,
}: RangeMarkProps) {
  if (estimate === null) {
    return <span className={styles.missing}>{missingText}</span>;
  }
  const { point, lo, hi } = estimate;
  const clippedLo = lo < domain[0];
  const clippedHi = hi > domain[1];
  const left = at(lo, domain);
  const right = at(hi, domain);
  const inside = reference !== undefined && reference >= domain[0] && reference <= domain[1];
  const range = span(lo, hi, format);
  return (
    <span
      className={[styles.wrap, compact ? styles.compact : "", fill ? styles.fill : ""].join(" ")}
    >
      <span className={styles.track} aria-hidden="true">
        {inside ? (
          <span
            data-role="reference"
            className={styles.reference}
            style={{ left: `${at(reference, domain)}%` }}
          />
        ) : null}
        <span
          data-role="bar"
          className={styles.bar}
          data-tone={tone}
          style={{ left: `${left}%`, width: `${right - left}%` }}
        />
        <span
          data-role="dot"
          className={styles.dot}
          data-tone={tone}
          style={{ left: `${at(point, domain)}%` }}
        />
      </span>
      {showEnds ? (
        <span data-role="ends" className={styles.ends}>
          {srText === undefined ? null : <span className={sr.srOnly}>{`${srText}, `}</span>}
          {srText === undefined ? <span className={sr.srOnly}>{`Likely at ${format(point)}, `}</span> : null}
          {clippedLo ? <span aria-hidden="true">{"\u2190 "}</span> : null}
          {clippedLo ? <span className={sr.srOnly}>beyond the scale, </span> : null}
          {range}
          {clippedHi ? <span aria-hidden="true">{" \u2192"}</span> : null}
          {clippedHi ? <span className={sr.srOnly}>, beyond the scale</span> : null}
        </span>
      ) : (
        <span className={sr.srOnly}>
          {srText ?? `Likely at ${format(point)}, between ${format(lo)} and ${format(hi)}`}
        </span>
      )}
    </span>
  );
}
