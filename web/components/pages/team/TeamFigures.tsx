"use client";

import { BigFigure } from "@/components/ui/BigFigure";
import { plain, signed } from "@/components/ui/format";
import { TeamField } from "@/components/charts/TeamField";
import type { FieldFile, Team } from "@/lib/data/types";
import type { TeamAnswer } from "@/lib/results/types";
import { fiveSentence, realNetSentence } from "@/components/pages/team/rosterState";

import styles from "./TeamPage.module.css";

export interface TeamFiguresProps {
  readonly answer: TeamAnswer;
  readonly team: Team;
  /** The season the team is from: its real net rating of that year is named beside the answer. */
  readonly season: string;
  readonly field: FieldFile;
  /** True when the roster is the real one, so the real season can be named beside the answer. */
  readonly real: boolean;
}

/** The hero rating, the real season, every real team season as dots, and offence and defence. */
export function TeamFigures({ answer, team, season, field, real }: TeamFiguresProps) {
  const realLine = real ? realNetSentence(field, season, team) : null;
  const five = fiveSentence(answer.fiveUsage);
  return (
    <div className={styles.figures}>
      <BigFigure
        size="hero"
        label="Projected net rating, points per 100 possessions"
        estimate={answer.ratings.net}
        format={(x) => signed(x, 1)}
      />
      {realLine === null ? null : <p className={styles.lead}>{realLine}</p>}
      <TeamField seasons={field.seasons} estimate={answer.ratings.net} />
      <div className={styles.sides}>
        <BigFigure
          size="side"
          label="Offence, points scored"
          estimate={answer.ratings.ortg}
          format={(x) => plain(x, 1)}
        />
        <BigFigure
          size="side"
          label="Defence, points allowed (fewer is better)"
          estimate={answer.ratings.drtg}
          format={(x) => plain(x, 1)}
        />
      </div>
      {five === null ? null : (
        <p className={styles.five}>
          <span className={styles.fiveText}>{five}</span>
        </p>
      )}
    </div>
  );
}
