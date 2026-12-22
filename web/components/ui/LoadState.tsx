import { Button } from "@/components/ui/Button";

import styles from "./LoadState.module.css";

export type LoadStateKind = "loading" | "error" | "notConnected" | "empty";

export interface LoadStateProps {
  readonly state: LoadStateKind;
  /** Replaces the default heading for the state. */
  readonly title?: string;
  /** Replaces the default sentence for the state. */
  readonly text?: string;
  /** Shown as a Retry button on the error state only. */
  readonly onRetry?: () => void;
  /** Keeps the height of what this stands in for, so the page does not jump. */
  readonly minHeight?: number;
}

const DEFAULTS: Record<LoadStateKind, { title: string; text: string }> = {
  loading: {
    title: "Working out the numbers",
    text: "This can take a moment. Your choices are kept.",
  },
  error: {
    title: "The numbers did not load",
    text: "Something went wrong while getting them. Your choices are kept.",
  },
  notConnected: {
    title: "Not connected yet",
    text: "The numbers are not connected yet. You can already build a team here.",
  },
  empty: {
    title: "Nothing to show yet",
    text: "Pick a player or a team to see a result here.",
  },
};

/** What a page shows instead of an answer: loading, an error with Retry, not connected, or empty. */
export function LoadState({ state, title, text, onRetry, minHeight }: LoadStateProps) {
  const copy = DEFAULTS[state];
  const isError = state === "error";
  return (
    <div
      className={styles.box}
      style={minHeight === undefined ? undefined : { minHeight: `${minHeight}px` }}
      role={isError ? "alert" : "status"}
    >
      <p className={styles.title}>{title ?? copy.title}</p>
      <p className={styles.text}>{text ?? copy.text}</p>
      {isError && onRetry !== undefined ? (
        <Button variant="main" onPress={onRetry}>
          Retry
        </Button>
      ) : null}
    </div>
  );
}
