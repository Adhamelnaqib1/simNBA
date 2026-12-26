"use client";

import type { RefObject } from "react";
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
  /** Whether the list takes focus on open. A dialog with a search box turns this off. */
  readonly autoFocus?: boolean;
  /** Lets a search box above the list move focus into it. */
  readonly listRef?: RefObject<HTMLDivElement | null>;
}

/**
 * A plain list of choices. Disabled options stay visible with the reason written out. When there
 * is a current option it takes focus on open; otherwise the first option does.
 */
export function OptionList({
  label,
  options,
  onPick,
  current,
  emptyText,
  autoFocus = true,
  listRef,
}: OptionListProps) {
  return (
    <ListBox
      ref={listRef}
      aria-label={label}
      className={styles.list}
      items={options}
      autoFocus={autoFocus}
      // Single selection also without a current option: only then does Space press a row.
      selectionMode="single"
      selectedKeys={current === undefined ? [] : [current]}
      // Escape must reach the dialog, not clear the selection.
      escapeKeyBehavior="none"
      renderEmptyState={() => <p className={styles.empty}>{emptyText ?? "Nothing to choose."}</p>}
    >
      {(option: Option) => {
        const marked = option.key === current;
        const hasDetail = option.detail !== undefined || option.disabledReason !== undefined || marked;
        return (
          <ListBoxItem
            id={option.key}
            textValue={option.text}
            isDisabled={option.disabledReason !== undefined}
            // The item's own press, because a selection change misses the option already selected.
            onPress={() => onPick(option.key)}
            className={styles.item}
          >
            <span className={styles.text}>{option.text}</span>
            {hasDetail ? (
              <span className={styles.detail}>
                {[option.detail, marked ? "Current" : undefined, option.disabledReason]
                  .filter(Boolean)
                  .join(", ")}
              </span>
            ) : null}
          </ListBoxItem>
        );
      }}
    </ListBox>
  );
}
