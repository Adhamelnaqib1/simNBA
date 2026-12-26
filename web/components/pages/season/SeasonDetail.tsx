"use client";

import { Standings } from "@/components/pages/season/Standings";
import type { StandingRow } from "@/components/pages/season/seasonTable";
import {
  basisLine,
  minutesLines,
  seedLine,
  testParagraph,
  unratedLine,
} from "@/components/pages/season/seasonWords";
import type { Conference, SeasonIndex } from "@/lib/data/types";
import type { SeasonAnswer } from "@/lib/results/types";

import styles from "./SeasonPage.module.css";

export interface SeasonDetailProps {
  readonly answer: SeasonAnswer;
  readonly tables: Record<Conference, readonly StandingRow[]>;
  /** The players without a rating, named. Empty when every player has one. */
  readonly unratedNames: readonly string[];
  readonly playing: string;
  /** The season the built team is from. */
  readonly builtSeason: string;
  /** The season the rosters were read for. */
  readonly currentSeason: string;
  readonly test: SeasonIndex["test"];
}

/**
 * Under the editor, at full width: the standings of both conferences, then the notes. Each note says
 * one thing; the tiers and the rating are said in the estimate box beside the court, not here.
 */
export function SeasonDetail({
  answer,
  tables,
  unratedNames,
  playing,
  builtSeason,
  currentSeason,
  test,
}: SeasonDetailProps) {
  const unrated = unratedLine(unratedNames);
  return (
    <div className={styles.detail}>
      <h2 className={styles.sub}>Standings</h2>
      <Standings tables={tables} />
      <div className={styles.quietBlock}>
        {unrated === null ? null : <p className={styles.quiet}>{unrated}</p>}
        {minutesLines(playing, builtSeason, currentSeason, answer.games).map((line) => (
          <p key={line} className={styles.quiet}>
            {line}
          </p>
        ))}
        <p className={styles.quiet}>{testParagraph(test)}</p>
        <p className={styles.quiet}>{`${basisLine(answer.seasons)} ${seedLine(answer.seed)}`}</p>
      </div>
    </div>
  );
}
