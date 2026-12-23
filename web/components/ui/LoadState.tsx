import { Button } from "@/components/ui/Button";

import styles from "./LoadState.module.css";

export type LoadStateKind = "loading" | "error" | "notConnected" | "empty";

export interface LoadStateProps {
  readonly state: LoadStateKind;
  /** Replaces the default heading for the state. */
  readonly title?: string;
  /** The sentence for the state. The page passes it; there is no default about the tool. */
  readonly text: string;
  /** Shown as a Retry button on the error state only. */
  readonly onRetry?: () => void;
  /** Keeps the height of what this stands in for, so the page does not jump. */
  readonly minHeight?: number;
  /** No box, border or background: for a panel that already draws its own frame. */
  readonly plain?: boolean;
  /**
   * Whether this is a live status region. A page that announces the same words in its own status
   * line passes false, so the words are not spoken twice.
   */
  readonly live?: boolean;
}

const TITLES: Record<LoadStateKind, string> = {
  loading: "Working out the numbers",
  error: "The numbers did not load",
  notConnected: "Not connected yet",
  empty: "Nothing to show yet",
};

/**
 * What a page shows instead of an answer. The status region is in place before its text changes,
 * so a screen reader announces the change; an error keeps Retry beside it. A page keeps one
 * LoadState mounted while its state changes: do not unmount and mount it again, or the
 * announcement is lost.
 */
export function LoadState({
  state,
  title,
  text,
  onRetry,
  minHeight,
  plain = false,
  live = true,
}: LoadStateProps) {
  const isError = state === "error";
  const liveProps: { role?: "status"; "aria-live"?: "assertive" | "polite" } = live
    ? { role: "status", "aria-live": isError ? "assertive" : "polite" }
    : {};
  return (
    <div
      className={plain ? `${styles.box} ${styles.plain}` : styles.box}
      style={minHeight === undefined ? undefined : { minHeight: `${minHeight}px` }}
      data-state={state}
      data-plain={plain ? "true" : undefined}
      {...liveProps}
    >
      <p className={styles.title}>{title ?? TITLES[state]}</p>
      <p className={styles.text}>{text}</p>
      {isError && onRetry !== undefined ? (
        <Button variant="main" onPress={onRetry}>
          Retry
        </Button>
      ) : null}
    </div>
  );
}
