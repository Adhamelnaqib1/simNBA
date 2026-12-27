"use client";

import { Button } from "@/components/ui/Button";
import { TestNote } from "@/components/ui/TestNote";
import type { WinBar } from "@/components/pages/season/seasonTable";
import { WinsChart } from "@/components/pages/season/WinsChart";
import {
  averageWins,
  gamesLine,
  placeLines,
  realRecordLine,
  usuallyBetween,
} from "@/components/pages/season/seasonWords";
import type { Conference } from "@/lib/data/types";
import type { SeasonAnswer } from "@/lib/results/types";

import styles from "./SeasonPage.module.css";

export interface SeasonResultProps {
  readonly answer: SeasonAnswer;
  /** The result's title: the built team, its season when that differs, and the season played. */
  readonly title: string;
  /** The built team's name for the chart's words, as the standings name it. */
  readonly chartName: string;
  /** The team it replaces, by city, as the sentence about its record names it. */
  readonly replacedCity: string;
  /** The built row's conference: the place sentences are about it. */
  readonly conf: Conference;
  readonly bars: readonly WinBar[];
  /** True while a year's teams load or have failed: New games waits, as Play does. */
  readonly busy: boolean;
  /** The replaced team's real record that season, or null when the season is not over. */
  readonly record: { readonly w: number; readonly l: number } | null;
  /** The tiers and the first season of the one rating, said once in the estimate box. */
  readonly ratingFrom: string;
  readonly onNewGames: () => void;
}

/** The summary beside the court: the average wins, the range, the real record, the chart and the place. */
export function SeasonResult({
  answer,
  title,
  chartName,
  replacedCity,
  conf,
  bars,
  record,
  ratingFrom,
  busy,
  onNewGames,
}: SeasonResultProps) {
  const { wins } = answer;
  return (
    <div className={styles.result}>
      <h2 tabIndex={-1} className={styles.winner}>
        {title}
      </h2>
      <p className={styles.average}>{averageWins(wins.point)}</p>
      <p className={styles.averageWords}>average wins</p>
      <p>{usuallyBetween(wins)}</p>
      <p>{gamesLine(answer.games)}</p>
      <p>{realRecordLine(replacedCity, record)}</p>
      <WinsChart bars={bars} teamName={chartName} average={wins.point} />
      <h3 className={styles.sub}>Place in the conference</h3>
      {placeLines(conf, answer.place).map((line) => (
        <p key={line}>{line}</p>
      ))}
      <TestNote tiers={answer.tiers} ratingFrom={ratingFrom} testedHref="/tested/#season-simulator">
        The range is the spread of the simulated seasons, not a forecast.
      </TestNote>
      <Button isDisabled={busy} onPress={onNewGames}>
        New games
      </Button>
    </div>
  );
}
