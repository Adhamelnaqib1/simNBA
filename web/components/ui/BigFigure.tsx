import { span } from "@/components/ui/format";
import type { Estimate } from "@/lib/results/types";

import styles from "./BigFigure.module.css";

export interface BigFigureProps {
  readonly label: string;
  readonly estimate: Estimate;
  readonly format: (x: number) => string;
}

/** The one number of a screen, large, with its likely range written beside it. */
export function BigFigure({ label, estimate, format }: BigFigureProps) {
  return (
    <div className={styles.figure}>
      <p className={styles.label}>{label}</p>
      <p className={styles.row}>
        <span className={styles.value}>{format(estimate.point)}</span>
        <span className={styles.likely}>Likely between {span(estimate.lo, estimate.hi, format)}</span>
      </p>
    </div>
  );
}
