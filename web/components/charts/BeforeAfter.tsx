import { RangeMark } from "@/components/ui/RangeMark";
import { linearScale, niceTicks } from "@/components/charts/scale";
import { span } from "@/components/ui/format";
import type { Estimate } from "@/lib/results/types";

import styles from "./BeforeAfter.module.css";

/** Plot positions are percentages of the track, so the axis labels follow a fluid column. */
const PERCENT = 100;

export interface BeforeAfterProps {
  readonly label: string;
  readonly before: Estimate;
  readonly after: Estimate;
  readonly domain: readonly [number, number];
  readonly format: (x: number) => string;
  /** A line across both marks. None is drawn unless one is given. */
  readonly reference?: number;
  /** The colour of the after mark. "other" is the second team, so its colour stays with it. */
  readonly tone?: "accent" | "other";
}

/**
 * A whole tick is written as a whole number ("+10", "0"), so the axis does not read "+10.0". Any
 * other tick keeps the decimals the caller's format gives it.
 */
export function tickText(tick: number, format: (x: number) => string): string {
  const text = format(tick);
  return Number.isInteger(tick) ? text.replace(/\.0(?!\d)/, "") : text;
}

/** Both ends in words; an end past the scale keeps its true value and gets an arrow. */
function endsText(
  estimate: Estimate,
  domain: readonly [number, number],
  format: (x: number) => string,
): string {
  const left = estimate.lo < domain[0] ? "\u2190 " : "";
  const right = estimate.hi > domain[1] ? " \u2192" : "";
  return `${left}${span(estimate.lo, estimate.hi, format)}${right}`;
}

/**
 * Two range marks on one shared axis, labelled. The marks fill their column, so the axis and the
 * marks always share one width. Before is neutral grey; after is the accent. The second team's
 * colour is never used here, so orange only ever means the second team.
 */
export function BeforeAfter({
  label,
  before,
  after,
  domain,
  format,
  reference,
  tone = "accent",
}: BeforeAfterProps) {
  const x = linearScale(domain, [0, PERCENT]);
  const ticks = niceTicks(domain, 3);
  return (
    <figure className={styles.figure}>
      <figcaption className={styles.label}>{label}</figcaption>
      <span className={styles.name}>Before</span>
      <span className={styles.mark}>
        <RangeMark
          estimate={before}
          domain={domain}
          format={format}
          reference={reference}
          tone="muted"
          showEnds={false}
          fill
        />
      </span>
      <span className={styles.ends} aria-hidden="true">
        {endsText(before, domain, format)}
      </span>
      <span className={styles.name}>After</span>
      <span className={styles.mark}>
        <RangeMark
          estimate={after}
          domain={domain}
          format={format}
          reference={reference}
          tone={tone}
          showEnds={false}
          fill
        />
      </span>
      <span className={styles.ends} aria-hidden="true">
        {endsText(after, domain, format)}
      </span>
      <span className={styles.name} aria-hidden="true" />
      <span className={styles.axis} aria-hidden="true">
        {ticks.map((tick) => (
          <span
            key={tick}
            className={styles.tick}
            style={{ left: `${x(tick)}%` }}
          >
            {tickText(tick, format)}
          </span>
        ))}
      </span>
      <span className={styles.ends} aria-hidden="true" />
    </figure>
  );
}
