import type { ReactNode } from "react";

import styles from "./PageHead.module.css";

export interface PageHeadProps {
  readonly title: string;
  /** The action buttons, at the right of the title. */
  readonly children?: ReactNode;
  /** One optional line under the title. */
  readonly note?: string;
}

/** The title of a tool page with its actions. Below 720px the actions go under the title. */
export function PageHead({ title, children, note }: PageHeadProps) {
  return (
    <header className={styles.head}>
      <div className={styles.title}>
        <h1>{title}</h1>
        {note === undefined ? null : <p className={styles.note}>{note}</p>}
      </div>
      {children === undefined ? null : <div className={styles.pick}>{children}</div>}
    </header>
  );
}
