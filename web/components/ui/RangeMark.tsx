import { span } from "@/components/ui/format";
import type { Estimate } from "@/lib/results/types";

import sr from "./srOnly.module.css";
import styles from "./RangeMark.module.css";

export interface RangeMarkProps {
  /** The estimate and its likely range; null when there is no answer for this row. */
  readonly estimate: Estimate | null;
  /** The scale both ends are placed on. A column of marks shares one domain. */
  readonly domain: readonly [number, number];
  readonly format: (x: number) => string;
  /** A thin line drawn across the bar, for example "no change". */
  readonly reference?: number;
  /** "accent" is this team or player; "other" is the second team. */
  readonly tone?: "accent" | "other";
  /** The two ends as text beside the mark. On by default. */
  readonly showEnds?: boolean;
  /** Said in words where there is no estimate. Never a 0. */
  readonly missingText?: string;
  /** On a phone the mark goes and the ends stay. */
  readonly compact?: boolean;
}

/** Where a value sits on the scale, as a percentage of the track, held inside the track. */
function at(value: number, [d0, d1]: readonly [number, number]): number {
  if (d1 === d0) return 50;
  const share = (value - d0) / (d1 - d0);
  return Math.min(100, Math.max(0, share * 100));
}

/**
 * A dot on a bar, over a thin reference line, with both ends written out as text. Ends that
 * fall off the scale keep their true value and get a visible arrow, so the bar never lies.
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
}: RangeMarkProps) {
  if (estimate === null) {
    return <span className={styles.missing}>{missingText}</span>;
  }
  const { point, lo, hi } = estimate;
  const clippedLo = lo < domain[0];
  const clippedHi = hi > domain[1];
  const left = at(lo, domain);
  const right = at(hi, domain);
  return (
    <span className={`${styles.wrap} ${compact ? styles.compact : ""}`}>
      <span className={styles.track} aria-hidden="true">
        {reference === undefined ? null : (
          <span className={styles.reference} style={{ left: `${at(reference, domain)}%` }} />
        )}
        <span
          className={styles.bar}
          data-tone={tone}
          style={{ left: `${left}%`, width: `${right - left}%` }}
        />
        <span className={styles.dot} data-tone={tone} style={{ left: `${at(point, domain)}%` }} />
      </span>
      {showEnds ? (
        <span className={styles.ends}>
          <span className={sr.srOnly}>{`Likely at ${format(point)}, `}</span>
          {clippedLo ? <span aria-hidden="true">{"\u2190 "}</span> : null}
          {clippedLo ? <span className={sr.srOnly}>beyond the scale, </span> : null}
          {span(lo, hi, format)}
          {clippedHi ? <span aria-hidden="true">{" \u2192"}</span> : null}
          {clippedHi ? <span className={sr.srOnly}>, beyond the scale</span> : null}
        </span>
      ) : null}
    </span>
  );
}
