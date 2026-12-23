"use client";

import { Switch } from "react-aria-components";

import styles from "./TableSwitch.module.css";

export interface TableSwitchProps {
  readonly isSelected: boolean;
  readonly onChange: (isSelected: boolean) => void;
}

/** Swaps a chart for its table. The table holds the same numbers, for keyboard and screen reader users. */
export function TableSwitch({ isSelected, onChange }: TableSwitchProps) {
  return (
    <Switch className={styles.switch} isSelected={isSelected} onChange={onChange}>
      <span className={styles.indicator} aria-hidden="true" />
      Show as table
    </Switch>
  );
}
