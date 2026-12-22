import type { Estimate } from "@/lib/results/types";

import styles from "./BigFigure.module.css";

export interface BigFigureProps {
  readonly label: string;
  readonly estimate: Estimate;
  readonly format: (x: number) => string;
  /** "hero" is the one number of a screen; "side" is a figure beside another. */
  readonly size: "hero" | "side";
  /** Writes the range from its two formatted ends. The default is "Likely between A and B". */
  readonly rangeWords?: (low: string, high: string) => string;
}

/** A large figure with its likely range written beside it, in the format the page gives. */
export function BigFigure({
  label,
  estimate,
  format,
  size,
  rangeWords = (low, high) => `Likely between ${low} and ${high}`,
}: BigFigureProps) {
  return (
    <div className={styles.figure} data-size={size}>
      <p className={styles.label}>{label}</p>
      <p className={styles.row}>
        <span className={size === "hero" ? styles.hero : styles.side}>{format(estimate.point)}</span>
        <span className={styles.likely}>
          {rangeWords(format(estimate.lo), format(estimate.hi))}
        </span>
      </p>
    </div>
  );
}
