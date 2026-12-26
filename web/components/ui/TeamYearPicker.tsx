"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Input, Label, SearchField } from "react-aria-components";

import { LoadState } from "@/components/ui/LoadState";
import { count } from "@/components/ui/format";
import { OptionList } from "@/components/ui/OptionList";
import { PickerDialog } from "@/components/ui/PickerDialog";
import type { TeamPickerTeam } from "@/components/ui/TeamPicker";
import { searchNames } from "@/components/ui/search";

import sr from "@/components/ui/srOnly.module.css";
import styles from "./TeamYearPicker.module.css";

export interface TeamYearPickerProps {
  readonly heading: string;
  /** The seasons to choose from, newest first. */
  readonly seasons: readonly string[];
  /** The team on the page now: the dialog opens on its season and marks it. */
  readonly current: { readonly season: string; readonly team: number } | null;
  /** The teams of one season. Called again each time the season changes or Retry is pressed. */
  readonly load: (season: string) => Promise<readonly TeamPickerTeam[]>;
  readonly onPick: (season: string, teamId: number) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** What the list shows for the season chosen: its teams, or why they are not there yet. */
type Shown =
  | { readonly status: "loading" }
  | { readonly status: "ready"; readonly teams: readonly TeamPickerTeam[] }
  | { readonly status: "error" };

/** The teams of a season, held with the season they belong to, so an old answer is never shown as a new one. */
type Result = { readonly season: string; readonly shown: Shown };

const NO_TEAMS: readonly TeamPickerTeam[] = [];

/** What to show for `season`: the answer held, only when it is for that season; loading otherwise. */
export function shownFor(result: Result, season: string): Shown {
  return result.season === season ? result.shown : { status: "loading" };
}

/**
 * A season picker with the teams of that season under it: one dialog, so one choice of year and team.
 * The dialog opens on the current season. Changing the season loads its teams; a late answer for a
 * season left behind is ignored, and the team on the page stays until a team is picked.
 */
export function TeamYearPicker({ heading, seasons, current, load, onPick, isOpen, onOpenChange }: TeamYearPickerProps) {
  return (
    <PickerDialog heading={heading} isOpen={isOpen} onOpenChange={onOpenChange}>
      <TeamYearBody
        seasons={seasons}
        current={current}
        load={load}
        onPick={(season, teamId) => {
          onPick(season, teamId);
          onOpenChange(false);
        }}
      />
    </PickerDialog>
  );
}

type TeamYearBodyProps = Omit<TeamYearPickerProps, "heading" | "isOpen" | "onOpenChange">;

/** Mounted each time the dialog opens, so every opening starts on the current season. */
function TeamYearBody({ seasons, current, load, onPick }: TeamYearBodyProps) {
  const selectId = useId();
  const selectRef = useRef<HTMLSelectElement>(null);
  const [season, setSeason] = useState(current?.season ?? seasons[0] ?? "");
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<Result>({ season, shown: { status: "loading" } });
  const [query, setQuery] = useState("");

  useEffect(() => {
    // A season left before its answer came is dropped: its late answer must not reach the list.
    let live = true;
    load(season).then(
      (teams) => {
        if (live) setResult({ season, shown: { status: "ready", teams } });
      },
      () => {
        if (live) setResult({ season, shown: { status: "error" } });
      },
    );
    return () => {
      live = false;
    };
  }, [season, attempt, load]);

  const shown = shownFor(result, season);

  const teams = useMemo(() => (shown.status === "ready" ? shown.teams : NO_TEAMS), [shown]);
  const named = useMemo(() => teams.map((team) => ({ ...team, name: `${team.city} ${team.name}` })), [teams]);
  const matches = useMemo(() => searchNames(named, query), [named, query]);

  // Retry is part of the error text, which goes when the teams load again: focus goes to the season.
  const retry = (): void => {
    setResult({ season, shown: { status: "loading" } });
    setAttempt((n) => n + 1);
    selectRef.current?.focus();
  };

  // One status line, mounted for every state, so a change of its text is announced.
  const status = statusOf(shown, season, query, matches.length);

  return (
    <div className={styles.body}>
      <div className={styles.year}>
        <label htmlFor={selectId}>Season</label>
        {/* The select keeps focus when the season changes: only the list below is replaced. */}
        <select
          ref={selectRef}
          id={selectId}
          className={styles.select}
          value={season}
          autoFocus
          onChange={(event) => {
            setSeason(event.currentTarget.value);
            setQuery("");
          }}
        >
          {seasons.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>
      {shown.status === "loading" ? (
        <LoadState
          state="loading"
          title="Loading the teams"
          text={`Getting the teams of ${season}.`}
          plain
          minHeight={240}
          live={false}
        />
      ) : null}
      {shown.status === "error" ? (
        <LoadState
          state="error"
          title="The teams did not load"
          text={`The teams of ${season} could not be read. Try again.`}
          onRetry={retry}
          plain
          minHeight={240}
          live={false}
        />
      ) : null}
      {shown.status === "ready" ? (
        <>
          <SearchField className={styles.search} value={query} onChange={setQuery}>
            <Label>Search teams</Label>
            <Input className={styles.input} placeholder="Type a city or name" />
          </SearchField>
          <OptionList
            label={`Teams of ${season}`}
            options={matches.map((team) => ({
              key: String(team.id),
              text: team.name,
              detail: team.abbr,
            }))}
            current={current !== null && current.season === season ? String(current.team) : undefined}
            emptyText="No team to choose."
            // The select has focus when the dialog opens; the list takes it only when the reader moves there.
            autoFocus={false}
            onPick={(key) => onPick(season, Number(key))}
          />
        </>
      ) : null}
      <p role="status" aria-live="polite" className={shown.status === "ready" ? styles.count : sr.srOnly}>
        {status}
      </p>
    </div>
  );
}

/** The one line that says what the list holds: loading, the failure, or how many teams match. */
function statusOf(shown: Shown, season: string, query: string, matches: number): string {
  if (shown.status === "loading") return `Getting the teams of ${season}.`;
  if (shown.status === "error") return `The teams of ${season} could not be read. Try again.`;
  if (matches === 0) return `No team matches "${query.trim()}".`;
  return `${count(matches)} ${matches === 1 ? "team" : "teams"} in ${season}.`;
}
