import type { ReactNode } from "react";

import styles from "./Columns.module.css";

export interface ColumnsProps {
  readonly children: ReactNode;
}

/** Two columns side by side, one under the other at 1100px and below. */
export function Columns({ children }: ColumnsProps) {
  return <div className={styles.board}>{children}</div>;
}
