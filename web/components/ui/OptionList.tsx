"use client";

import { ListBox, ListBoxItem } from "react-aria-components";

import styles from "./OptionList.module.css";

export interface Option {
  /** Unique within the list. */
  readonly key: string;
  readonly text: string;
  /** A second line in words, for example a position or "no rating". */
  readonly detail?: string;
  /** Shown but not chosen. The reason is said in words beside it. */
  readonly disabledReason?: string;
}

export interface OptionListProps {
  readonly label: string;
  readonly options: readonly Option[];
  readonly onPick: (key: string) => void;
  /** The option that is current. It is marked, and it takes focus when the list opens. */
  readonly current?: string;
  /** Shown in place of the list when there is nothing to choose. */
  readonly emptyText?: string;
}

/**
 * A plain list of choices. Disabled options stay visible with the reason written out. When there
 * is a current option it takes focus on open; otherwise the first option does.
 */
export function OptionList({ label, options, onPick, current, emptyText }: OptionListProps) {
  return (
    <ListBox
      aria-label={label}
      className={styles.list}
      items={options}
      autoFocus
      selectionMode={current === undefined ? "none" : "single"}
      selectedKeys={current === undefined ? [] : [current]}
      onAction={(key) => onPick(String(key))}
      renderEmptyState={() => <p className={styles.empty}>{emptyText ?? "Nothing to choose."}</p>}
    >
      {(option: Option) => (
        <ListBoxItem
          id={option.key}
          textValue={option.text}
          isDisabled={option.disabledReason !== undefined}
          className={styles.item}
        >
          <span className={styles.text}>{option.text}</span>
          {option.detail === undefined && option.disabledReason === undefined ? null : (
            <span className={styles.detail}>
              {[option.detail, option.disabledReason].filter(Boolean).join(", ")}
            </span>
          )}
        </ListBoxItem>
      )}
    </ListBox>
  );
}
