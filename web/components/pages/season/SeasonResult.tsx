"use client";

import { Button } from "@/components/ui/Button";
import { TestNote } from "@/components/ui/TestNote";
import type { WinBar, StandingRow } from "@/components/pages/season/seasonTable";
import { Standings } from "@/components/pages/season/Standings";
import { WinsChart } from "@/components/pages/season/WinsChart";
import {
  DATA_LINE,
  RATING_LINE,
  averageWins,
  basisLine,
  gamesLine,
  minutesLines,
  placeLines,
  realRecordLine,
  seedLine,
  testLines,
  unratedLine,
  usuallyBetween,
} from "@/components/pages/season/seasonWords";
import type { Conference, SeasonIndex } from "@/lib/data/types";
import type { SeasonAnswer } from "@/lib/results/types";

import styles from "./SeasonPage.module.css";

export interface SeasonResultProps {
  readonly answer: SeasonAnswer;
  /** The built team as it was in its own season. */
  readonly builtName: string;
  /** The season the team played. */
  readonly playing: string;
  /** The season the built team is from, and the season the rosters were read for. */
  readonly builtSeason: string;
  readonly currentSeason: string;
  /** The team it replaces, by city, as the sentence about its record names it. */
  readonly replacedCity: string;
  /** The built row's conference: the place sentences are about it. */
  readonly conf: Conference;
  readonly tables: Record<Conference, readonly StandingRow[]>;
  readonly bars: readonly WinBar[];
  /** The names of players without a rating, or null when every player has one. */
  /** The players without a rating, named. */
  readonly unratedNames: readonly string[];
  readonly test: SeasonIndex["test"];
  /** The first season the one rating covers. */
  readonly ratingFrom: string;
  readonly onNewGames: () => void;
}

/** The result of a season: the average wins, the real record, the chart, the place, the standings and the notes. */
export function SeasonResult({
  answer,
  builtName,
  playing,
  builtSeason,
  currentSeason,
  replacedCity,
  conf,
  tables,
  bars,
  unratedNames,
  test,
  ratingFrom,
  onNewGames,
}: SeasonResultProps) {
  const built = answer.table.find((row) => row.built);
  const { wins } = answer;
  const unrated = unratedLine(unratedNames);

  return (
    <div className={styles.result}>
      <h2 tabIndex={-1} className={styles.winner}>
        {`${builtName} in ${playing}`}
      </h2>
      <p className={styles.average}>{averageWins(wins.point)}</p>
      <p className={styles.averageWords}>average wins</p>
      <p>{usuallyBetween(wins)}</p>
      <p>{gamesLine(answer.games)}</p>
      <p>{realRecordLine(replacedCity, built?.record ?? null)}</p>
      <WinsChart bars={bars} teamName={builtName} seasons={answer.seasons} />
      <h3 className={styles.sub}>Place in the conference</h3>
      {placeLines(conf, answer.place).map((line) => (
        <p key={line}>{line}</p>
      ))}
      <h3 className={styles.sub}>Standings</h3>
      <Standings tables={tables} />
      <div className={styles.quietBlock}>
        {unrated === null ? null : <p className={styles.quiet}>{unrated}</p>}
        {minutesLines(playing, builtSeason, currentSeason, answer.games).map((line) => (
          <p key={line} className={styles.quiet}>
            {line}
          </p>
        ))}
        <p className={styles.quiet}>{RATING_LINE}</p>
        <p className={styles.quiet}>{DATA_LINE}</p>
        {testLines(test).map((line) => (
          <p key={line} className={styles.quiet}>
            {line}
          </p>
        ))}
        <p className={styles.quiet}>{`${basisLine(answer.seasons)} ${seedLine(answer.seed)}`}</p>
      </div>
      <TestNote tiers={answer.tiers} ratingFrom={ratingFrom}>
        The range is the spread of the simulated seasons, not a forecast.
      </TestNote>
      <Button onPress={onNewGames}>New games</Button>
    </div>
  );
}
