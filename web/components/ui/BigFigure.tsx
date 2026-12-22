import type { Estimate } from "@/lib/results/types";

import styles from "./BigFigure.module.css";

export interface BigFigureProps {
  readonly label: string;
  readonly estimate: Estimate;
  readonly format: (x: number) => string;
  /** "hero" is the one number of a screen; "side" is a figure beside another. */
  readonly size: "hero" | "side";
}

/** A large figure with its likely range written beside it, in the format the page gives. */
export function BigFigure({ label, estimate, format, size }: BigFigureProps) {
  return (
    <div className={styles.figure} data-size={size}>
      <p className={styles.label}>{label}</p>
      <p className={styles.row}>
        <span className={size === "hero" ? styles.hero : styles.side}>{format(estimate.point)}</span>
        <span className={styles.likely}>
          {`Likely between ${format(estimate.lo)} and ${format(estimate.hi)}`}
        </span>
      </p>
    </div>
  );
}
