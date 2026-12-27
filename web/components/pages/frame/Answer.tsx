"use client";

import { type ReactNode, useEffect, useState } from "react";

import { Button } from "@/components/ui/Button";
import { LoadState } from "@/components/ui/LoadState";
import { problemSentence } from "@/components/ui/problemText";
import sr from "@/components/ui/srOnly.module.css";
import type { Side } from "@/lib/results/types";
import type { AnswerState } from "@/lib/results/useAnswer";

import styles from "./Answer.module.css";

/** A fast answer never shows the working state: it would only flash. */
const WAIT_MS = 150;

/** A question that takes longer than this is said to be working out; a shorter one is not. */
const SLOW_MS = 1000;

/** The updated answers are said once, after no new question has come for this long. */
const RESTED_MS = 1000;

const FAILED_TEXT = "The numbers could not be worked out.";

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
  /** Says the first finished answer on the page too, for a page whose first Play the reader must hear. */
  readonly announceFirst?: boolean;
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

/** What the panel has seen: the last ready value, the new answers counted so far, and a gap. */
interface Seen<T> {
  readonly value: T | undefined;
  readonly count: number;
  /** A problem or a failure came since the last ready value: the next good answer is news. */
  readonly gap: boolean;
}

/**
 * How many new ready answers this panel has shown. The first answer on a page does not count, unless
 * the page asks for it (`announceFirst`): the reader has not seen anything change yet. After a problem
 * or a failure the next good answer does count, even when it equals the answer before, because the
 * reader has just heard that it failed.
 */
function useNewAnswerCount<T>(state: AnswerState<T>, announceFirst: boolean): number {
  const [seen, setSeen] = useState<Seen<T> | null>(null);
  if (state.status === "problem" || state.status === "failed") {
    if (seen === null) setSeen({ value: undefined, count: 0, gap: true });
    else if (!seen.gap) setSeen({ ...seen, gap: true });
    return seen?.count ?? 0;
  }
  if (state.status !== "ready") return seen?.count ?? 0;
  if (seen !== null && !seen.gap && seen.value === state.value) return seen.count;
  // Our own state, set while drawing: React draws again at once with the new value.
  const count = seen === null ? (announceFirst ? 1 : 0) : seen.count + 1;
  setSeen({ value: state.value, count, gap: false });
  return seen?.count ?? 0;
}

/** The count once it has stayed the same for `ms`, so a burst of new answers is said once. */
function useRested(count: number, ms: number): number {
  const [rested, setRested] = useState(0);
  useEffect(() => {
    if (count === 0) return undefined;
    const timer = setTimeout(() => setRested(count), ms);
    return () => clearTimeout(timer);
  }, [count, ms]);
  return rested;
}

/**
 * Draws one answer in every state a question can end in. The tree has the same shape in every
 * state: the answer's body, then one status line, then Retry on a failure. Only the body's class
 * and `aria-busy` change, so focus inside an answer survives a new question. The status line is
 * the only live region, so each piece of text is announced once.
 */
export function Answer<T>({
  state,
  nameOf,
  sideName,
  idle,
  minHeight,
  canKeep,
  announceFirst = false,
  children,
}: AnswerProps<T>) {
  const old =
    state.status === "working" && state.previous !== null && canKeep(state.previous.key)
      ? state.previous
      : null;
  const waitedLong = useSettled(state.status === "working" && old === null, WAIT_MS);
  const newAnswers = useNewAnswerCount(state, announceFirst);
  const rested = useRested(newAnswers, RESTED_MS);

  let body: ReactNode = null;
  if (state.status === "idle") {
    body = idle;
  } else if (state.status === "working" && old !== null) {
    body = children(old.value);
  } else if (state.status === "working") {
    body = waitedLong ? (
      <LoadState
        state="loading"
        text="The new numbers are on their way."
        plain
        live={false}
      />
    ) : null;
  } else if (state.status === "ready") {
    body = children(state.value);
  }
  const kept = state.status === "working" && old !== null;
  const slowKept = useSettled(kept, SLOW_MS);

  // Visible words for a problem or a failure, spoken words for an update; never both for one event.
  let text = "";
  let visible = false;
  if (state.status === "problem") {
    text = problemSentence(state.problem, nameOf, sideName);
    visible = true;
  } else if (state.status === "failed") {
    text = FAILED_TEXT;
    visible = true;
  } else if (slowKept) {
    text = "Working out the new numbers";
  } else if (state.status === "ready" && newAnswers > 0 && rested === newAnswers) {
    // Only a ready answer is said: while a new question works, the last announcement is cleared.
    text = "Numbers updated";
  }

  return (
    <div className={styles.frame} style={{ minHeight: `${minHeight}px` }}>
      <div
        className={kept ? `${styles.body} ${styles.dim}` : styles.body}
        aria-busy={kept ? "true" : undefined}
        data-answer-body="true"
      >
        {body}
      </div>
      <p role="status" className={visible ? styles.status : sr.srOnly}>
        {text}
      </p>
      {state.status === "failed" ? (
        <div className={styles.retry}>
          <Button variant="main" onPress={state.retry}>
            Retry
          </Button>
        </div>
      ) : null}
    </div>
  );
}
