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
  /** Whether the list takes focus on open. A dialog with a search box turns this off. */
  readonly autoFocus?: boolean;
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
}: OptionListProps) {
  const selecting = current !== undefined;
  return (
    <ListBox
      aria-label={label}
      className={styles.list}
      items={options}
      autoFocus={autoFocus}
      selectionMode={selecting ? "single" : "none"}
      selectedKeys={selecting ? [current] : []}
      // With a current option, Escape must reach the dialog, not clear the selection.
      escapeKeyBehavior={selecting ? "none" : "clearSelection"}
      // Each item reports its own press. Selection-change and action handlers miss a press on the
      // option that is already selected, so they are not used when a current option exists.
      onAction={selecting ? undefined : (key) => onPick(String(key))}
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
            onPress={selecting ? () => onPick(option.key) : undefined}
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
