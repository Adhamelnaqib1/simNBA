import type { ReactNode } from "react";

import styles from "./Panel.module.css";

export interface PanelProps {
  /** The accessible name of the panel. */
  readonly label: string;
  readonly children: ReactNode;
  /** Marks the panel as busy while its answer is being worked out. */
  readonly busy?: boolean;
}

/** The white result panel that holds an answer. */
export function Panel({ label, children, busy }: PanelProps) {
  return (
    <section aria-label={label} aria-busy={busy === true ? true : undefined} className={styles.panel}>
      {children}
    </section>
  );
}
