"use client";

import { type ReactNode, useEffect, useState } from "react";

import { LoadState } from "@/components/ui/LoadState";
import { ProblemNote } from "@/components/ui/ProblemNote";
import sr from "@/components/ui/srOnly.module.css";
import type { Side } from "@/lib/results/types";
import type { AnswerState } from "@/lib/results/useAnswer";

import styles from "./Answer.module.css";

/** A fast answer never shows the working state: it would only flash. */
const WAIT_MS = 150;

export interface AnswerProps<T> {
  readonly state: AnswerState<T>;
  readonly nameOf: (playerId: number) => string;
  readonly sideName?: (side: Side) => string;
  /** What to do first, shown before any question is asked. */
  readonly idle: ReactNode;
  /** Keeps the space the answer will fill, so the page does not jump. */
  readonly minHeight: number;
  /** Whether the last good answer, under this key, is about the same subject and may be shown as old. */
  readonly canKeep: (key: string) => boolean;
  readonly children: (value: T) => ReactNode;
}

/** True once `on` has stayed true for `ms`. It turns false at once when `on` does. */
function useSettled(on: boolean, ms: number): boolean {
  const [elapsed, setElapsed] = useState(false);
  useEffect(() => {
    if (!on) return undefined;
    const timer = setTimeout(() => setElapsed(true), ms);
    return () => {
      clearTimeout(timer);
      setElapsed(false);
    };
  }, [on, ms]);
  return on && elapsed;
}

/**
 * True for a ready answer that is new since the first one this panel showed. The first answer is
 * not announced: the reader has not seen anything change yet.
 */
function useAnnouncement<T>(state: AnswerState<T>): boolean {
  const [seen, setSeen] = useState<{ value: T; announce: boolean } | null>(null);
  if (state.status !== "ready") return false;
  if (seen === null || seen.value !== state.value) {
    // Our own state, set while drawing: React draws again at once with the new value.
    setSeen({ value: state.value, announce: seen !== null });
    return false;
  }
  return seen.announce;
}

/**
 * Draws one answer in every state a question can end in. Its live region is always in place, so
 * the words "Numbers updated" and "Working out the new numbers" are announced when they change.
 */
export function Answer<T>({
  state,
  nameOf,
  sideName,
  idle,
  minHeight,
  canKeep,
  children,
}: AnswerProps<T>) {
  const old =
    state.status === "working" && state.previous !== null && canKeep(state.previous.key)
      ? state.previous
      : null;
  const waitedLong = useSettled(state.status === "working" && old === null, WAIT_MS);
  const announce = useAnnouncement(state);

  let body: ReactNode;
  if (state.status === "idle") {
    body = idle;
  } else if (state.status === "working") {
    if (old !== null) {
      body = (
        <div className={styles.dim} aria-busy="true">
          {children(old.value)}
        </div>
      );
    } else {
      body = waitedLong ? (
        <LoadState state="loading" text="The new numbers are on their way." />
      ) : null;
    }
  } else if (state.status === "problem") {
    body = <ProblemNote problem={state.problem} nameOf={nameOf} sideName={sideName} />;
  } else if (state.status === "failed") {
    body = (
      <LoadState
        state="error"
        text="The numbers could not be worked out."
        onRetry={state.retry}
      />
    );
  } else {
    body = children(state.value);
  }

  let liveText = "";
  if (state.status === "working" && old !== null) liveText = "Working out the new numbers";
  if (announce) liveText = "Numbers updated";

  return (
    <div className={styles.frame} style={{ minHeight: `${minHeight}px` }}>
      {body}
      <p role="status" className={sr.srOnly}>
        {liveText}
      </p>
    </div>
  );
}
