"use client";

import { useId, useState } from "react";

import { teamOptions } from "@/components/pages/team/teamFiles";
import { Button } from "@/components/ui/Button";
import { LoadState } from "@/components/ui/LoadState";
import { TeamPicker } from "@/components/ui/TeamPicker";
import sr from "@/components/ui/srOnly.module.css";
import type { SeasonTeam } from "@/lib/data/types";

import styles from "./SeasonSetup.module.css";

export interface SeasonSetupProps {
  /** Every season the page can play, newest first. */
  readonly seasons: readonly string[];
  /** The season chosen: the one the teams below belong to, unless `loading` says they are still coming. */
  readonly playing: string;
  /** The teams of the season chosen. */
  readonly teams: readonly SeasonTeam[];
  /** The team of `playing` that the built team takes the place of. */
  readonly replaces: number;
  /** A season being loaded after a change of year. */
  readonly loading: string | null;
  /** A season whose file did not load: its Retry is offered. */
  readonly failed: string | null;
  /** One sentence on what changed with the year or the team, or "" when there is nothing to say. */
  readonly note: string;
  readonly playLabel: string;
  readonly onYear: (season: string) => void;
  readonly onRetry: () => void;
  readonly onReplaces: (teamId: number) => void;
  readonly onPlay: () => void;
}

/**
 * The choice of the season to play, the team it replaces, and the Play button. The team picker
 * lists the teams as they were in the chosen season, so the names are that year's.
 */
export function SeasonSetup({
  seasons,
  playing,
  teams,
  replaces,
  loading,
  failed,
  note,
  playLabel,
  onYear,
  onRetry,
  onReplaces,
  onPlay,
}: SeasonSetupProps) {
  const [picking, setPicking] = useState(false);
  const yearId = useId();
  const takesLabelId = useId();
  const takesId = useId();
  const replacedTeam = teams.find((team) => team.id === replaces);
  const replacedName = replacedTeam === undefined ? "" : `${replacedTeam.city} ${replacedTeam.name}`;
  const busy = loading !== null || failed !== null;

  return (
    <section aria-label="The season to play" className={styles.setup}>
      <div className={styles.fields}>
        <div className={styles.field}>
          <label htmlFor={yearId} className={styles.label}>
            Plays in the season
          </label>
          {/* The select keeps focus when the year changes; only the teams under it are replaced. */}
          <select
            id={yearId}
            className={styles.select}
            value={loading ?? failed ?? playing}
            onChange={(event) => onYear(event.currentTarget.value)}
          >
            {seasons.map((season) => (
              <option key={season} value={season}>
                {season}
              </option>
            ))}
          </select>
        </div>
        <div className={styles.field}>
          <span id={takesLabelId} className={styles.label}>
            Takes the place of
          </span>
          <Button
            id={takesId}
            aria-labelledby={`${takesLabelId} ${takesId}`}
            isDisabled={busy}
            onPress={() => setPicking(true)}
          >
            {replacedName}
          </Button>
        </div>
      </div>
      {loading === null ? null : (
        <LoadState
          state="loading"
          title="Loading the teams"
          text={`Getting the teams of ${loading}.`}
          plain
          minHeight={96}
          live={false}
        />
      )}
      {failed === null ? null : (
        <LoadState
          state="error"
          title="The teams did not load"
          text={`The teams of ${failed} could not be read. Try again.`}
          onRetry={onRetry}
          plain
          minHeight={96}
          live={false}
        />
      )}
      {/* Always mounted, so a change of year or team is announced; empty it takes no room. */}
      <p role="status" className={note === "" ? sr.srOnly : styles.note}>
        {note}
      </p>
      <div className={styles.play}>
        <Button variant="main" isDisabled={busy} onPress={onPlay}>
          {playLabel}
        </Button>
      </div>
      {picking ? (
        <TeamPicker
          heading={`Choose the team it replaces in ${playing}`}
          isOpen
          onOpenChange={(open) => {
            if (!open) setPicking(false);
          }}
          teams={teamOptions(teams)}
          current={replaces}
          onPick={onReplaces}
        />
      ) : null}
    </section>
  );
}
