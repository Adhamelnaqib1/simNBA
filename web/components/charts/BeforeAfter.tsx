import { RangeMark } from "@/components/ui/RangeMark";
import { linearScale, niceTicks } from "@/components/charts/scale";
import type { Estimate } from "@/lib/results/types";

import styles from "./BeforeAfter.module.css";

const TRACK = 160;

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
 * Two range marks on one shared axis, labelled. Before is neutral grey; after is the accent. The
 * second team's colour is never used here, so orange only ever means the second team.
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
  const x = linearScale(domain, [0, TRACK]);
  const ticks = niceTicks(domain, 2);
  return (
    <figure className={styles.figure}>
      <figcaption className={styles.label}>{label}</figcaption>
      <div className={styles.wrap}>
        <span className={styles.name}>Before</span>
        <RangeMark
          estimate={before}
          domain={domain}
          format={format}
          reference={reference}
          tone="muted"
        />
        <span className={styles.name}>After</span>
        <RangeMark
          estimate={after}
          domain={domain}
          format={format}
          reference={reference}
          tone={tone}
        />
        <span className={styles.name} aria-hidden="true" />
        <span className={styles.axis} aria-hidden="true">
          {ticks.map((tick) => (
            <span key={tick} className={styles.tick} style={{ left: `${(x(tick) / TRACK) * 100}%` }}>
              {format(tick)}
            </span>
          ))}
        </span>
      </div>
    </figure>
  );
}
