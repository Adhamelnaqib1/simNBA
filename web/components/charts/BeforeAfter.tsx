import { RangeMark } from "@/components/ui/RangeMark";
import { linearScale, niceTicks } from "@/components/charts/scale";
import type { Estimate } from "@/lib/results/types";

import styles from "./BeforeAfter.module.css";

const TRACK = 160;

export interface BeforeAfterProps {
  readonly before: Estimate;
  readonly after: Estimate;
  readonly domain: readonly [number, number];
  readonly format: (x: number) => string;
}

/** Two range marks on one shared axis, each labelled, so a change reads as the gap between them. */
export function BeforeAfter({ before, after, domain, format }: BeforeAfterProps) {
  const x = linearScale(domain, [0, TRACK]);
  const ticks = niceTicks(domain, 4);
  return (
    <div className={styles.wrap}>
      <div className={styles.row}>
        <span className={styles.name}>Before</span>
        <RangeMark estimate={before} domain={domain} format={format} reference={0} tone="other" />
      </div>
      <div className={styles.row}>
        <span className={styles.name}>After</span>
        <RangeMark estimate={after} domain={domain} format={format} reference={0} tone="accent" />
      </div>
      <div className={styles.row} aria-hidden="true">
        <span className={styles.name} />
        <span className={styles.axis}>
          {ticks.map((tick) => (
            <span key={tick} className={styles.tick} style={{ left: `${(x(tick) / TRACK) * 100}%` }}>
              {format(tick)}
            </span>
          ))}
        </span>
      </div>
    </div>
  );
}
