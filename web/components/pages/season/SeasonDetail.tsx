"use client";

import { Standings } from "@/components/pages/season/Standings";
import type { StandingRow } from "@/components/pages/season/seasonTable";
import {
  basisLine,
  minutesLines,
  seedLine,
  singleGameLine,
  testParagraph,
  unratedLine,
  unratedOpponentsLine,
} from "@/components/pages/season/seasonWords";
import { partialPbpLine } from "@/components/ui/words";
import type { Conference, SeasonIndex } from "@/lib/data/types";
import type { SeasonAnswer } from "@/lib/results/types";

import styles from "./SeasonPage.module.css";

export interface SeasonDetailProps {
  readonly answer: SeasonAnswer;
  readonly tables: Record<Conference, readonly StandingRow[]>;
  /** The built team's players without a rating, named. Empty when every player has one. */
  readonly unratedNames: readonly string[];
  /** Players on the other teams of the season played with no rating. */
  readonly opponentsUnrated: number;
  readonly playing: string;
  /** The season the built team is from. */
  readonly builtSeason: string;
  /** True while the built team is its season's real roster, not an edited one. */
  readonly real: boolean;
  /** The season the rosters were read for. */
  readonly currentSeason: string;
  readonly test: SeasonIndex["test"];
  /** Where the page's ratings go past the test's, as one sentence. */
  readonly ratingsLine: string;
}

/**
 * Under the editor, at full width: the standings of both conferences, then the notes. Each note says
 * one thing; the tiers and the rating are said in the estimate box beside the court, not here.
 */
export function SeasonDetail({
  answer,
  tables,
  unratedNames,
  opponentsUnrated,
  playing,
  builtSeason,
  real,
  currentSeason,
  test,
  ratingsLine,
}: SeasonDetailProps) {
  const unrated = unratedLine(unratedNames);
  const opponents = unratedOpponentsLine(opponentsUnrated, playing);
  const partial = partialPbpLine([playing, builtSeason]);
  return (
    <div className={styles.detail}>
      <h2 className={styles.sub}>Standings</h2>
      <Standings tables={tables} />
      <div className={styles.quietBlock}>
        {unrated === null ? null : <p className={styles.quiet}>{unrated}</p>}
        {opponents === null ? null : <p className={styles.quiet}>{opponents}</p>}
        {minutesLines(playing, builtSeason, currentSeason, answer.games, real).map((line) => (
          <p key={line} className={styles.quiet}>
            {line}
          </p>
        ))}
        {partial === null ? null : <p className={styles.quiet}>{partial}</p>}
        <p className={styles.quiet}>{testParagraph(test, ratingsLine)}</p>
        <p className={styles.quiet}>{singleGameLine()}</p>
        <p className={styles.quiet}>{`${basisLine(answer.seasons)} ${seedLine(answer.seed)}`}</p>
      </div>
    </div>
  );
}
