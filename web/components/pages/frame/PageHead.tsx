import { Children, isValidElement } from "react";
import type { ReactNode } from "react";

import styles from "./PageHead.module.css";

export interface PageHeadProps {
  readonly title: string;
  /** The quiet actions, at the right of the title. An absent one leaves nothing behind. */
  readonly children?: ReactNode;
  /** The page's one main action: its own row on a phone, set after the quiet ones. */
  readonly main?: ReactNode;
  /** One optional line under the title. */
  readonly note?: string;
}

/**
 * The title of a tool page with its actions. Below 720px the actions go under the title: the main
 * one takes a row of its own, and the quiet ones share the row above it, one line each.
 */
export function PageHead({ title, children, main, note }: PageHeadProps) {
  // toArray drops the absent ones (null, false), so an action that is not shown leaves no empty box.
  const actions = Children.toArray(children);
  const hasMain = main !== undefined && main !== null && main !== false;
  return (
    <header className={styles.head}>
      <div className={styles.title}>
        <h1>{title}</h1>
        {note === undefined ? null : <p className={styles.note}>{note}</p>}
      </div>
      {actions.length === 0 && !hasMain ? null : (
        <div className={styles.pick}>
          {actions.map((child, index) => (
            <div key={index} className={isMainAction(child) ? styles.main : styles.quiet}>
              {child}
            </div>
          ))}
          {hasMain ? <div className={styles.main}>{main}</div> : null}
        </div>
      )}
    </header>
  );
}

/** Whether an action is the page's main one: a Button given variant "main". */
function isMainAction(child: ReactNode): boolean {
  return isValidElement<{ variant?: string }>(child) && child.props.variant === "main";
}
