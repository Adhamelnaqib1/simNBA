"use client";

import { useEffect, useRef } from "react";

import { Button } from "@/components/ui/Button";
import { plain, signed } from "@/components/ui/format";
import { MinutesSlider } from "@/components/ui/MinutesSlider";
import { type RangeColumn, type RangeRow, RangeTable } from "@/components/ui/RangeTable";
import { niceDomain } from "@/components/charts/scale";
import { TEAM_MINUTES } from "@/lib/data/limits";
import type { Position } from "@/lib/data/types";
import type { TeamAnswer } from "@/lib/results/types";
import { type RosterState, BENCH, FLOOR } from "@/components/pages/team/rosterState";
import type { FileIndex } from "@/components/pages/team/teamFiles";
import { nameOf } from "@/components/pages/team/teamFiles";

import styles from "./TeamPage.module.css";

const COLUMNS: readonly RangeColumn[] = [
  { id: "pos", label: "Pos." },
  { id: "player", label: "Player", rowHeader: true },
  { id: "minutes", label: "Minutes", numeric: true },
  { id: "impact", label: "Impact", numeric: true },
];

/**
 * The name of the Players region: "Players, home team" beside an editor named "Home team", so two
 * editors on one page are told apart. The visible heading stays "Players", and a lone editor keeps it.
 */
export function playersName(editorName: string): string {
  if (!editorName.endsWith(" team")) return "Players";
  return `Players, ${editorName.slice(0, -" team".length).toLowerCase()} team`;
}

export interface PlayersSectionProps {
  /** The region's name: see playersName. */
  readonly label: string;
  readonly roster: RosterState;
  readonly index: FileIndex;
  /** The answer on screen (ready, or kept and dimmed); null while there is none. */
  readonly answer: TeamAnswer | null;
  /** Whether an answer is being worked out: the table is dimmed while it is. */
  readonly working: boolean;
  readonly editing: boolean;
  readonly onToggle: () => void;
  readonly onMinutes: (playerId: number, minutes: number) => void;
  readonly onMinutesEnd: () => void;
  readonly onRemove: (playerId: number) => void;
  /** Moves focus to the page's Add player button: where focus goes when the last player is removed. */
  readonly focusAdd: () => void;
}

/** The ids in the order the board shows them: the floor's places first, then the bench. Minutes never move this. */
function boardOrder(roster: RosterState): number[] {
  const floor = roster.placement[FLOOR.id] ?? [];
  const bench = roster.placement[BENCH.id] ?? [];
  return [...floor, ...bench].filter((id): id is number => id !== null);
}

/** Names that two players on this team share, so each of them gets a line that tells them apart. */
function sharedNames(roster: RosterState, index: FileIndex): ReadonlySet<string> {
  const seen = new Map<string, number>();
  for (const slot of roster.slots) {
    const name = nameOf(index, slot.playerId);
    seen.set(name, (seen.get(name) ?? 0) + 1);
  }
  return new Set([...seen].filter(([, n]) => n > 1).map(([name]) => name));
}

/** A player's name; where two players on the team share it, the season they last played tells them apart. */
function nameCell(playerId: number, index: FileIndex, shared: ReadonlySet<string>) {
  const name = nameOf(index, playerId);
  if (!shared.has(name)) return name;
  const last = index.playerById.get(playerId)?.lastSeason ?? "";
  return (
    <>
      {name}
      <br />
      <small className={styles.small}>{last}</small>
    </>
  );
}

function positionCell(pos: Position | null): string {
  return pos ?? "none";
}

/** The Players section: the minutes table, or the list where minutes and players are changed. */
export function PlayersSection({
  label,
  roster,
  index,
  answer,
  working,
  editing,
  onToggle,
  onMinutes,
  onMinutesEnd,
  onRemove,
  focusAdd,
}: PlayersSectionProps) {
  const shared = sharedNames(roster, index);
  const total = roster.slots.reduce((sum, s) => sum + s.minutes, 0);
  // Remove takes the player off the list, so focus would fall to the page: it moves to the row now
  // in the removed row's place, else the last row's Remove, else Add player.
  const list = useRef<HTMLUListElement>(null);
  // Whether the slider in use was moved by keys, so its run is closed by leaving it, not by each key.
  const byKey = useRef(false);
  function endRun(): void {
    byKey.current = false;
    onMinutesEnd();
  }
  const removedRow = useRef<number | null>(null);
  useEffect(() => {
    const row = removedRow.current;
    if (row === null) return;
    removedRow.current = null;
    const removes = list.current?.querySelectorAll<HTMLButtonElement>('button[aria-label^="Remove "]') ?? [];
    if (removes.length === 0) focusAdd();
    else removes[Math.min(row, removes.length - 1)]?.focus();
  });
  function remove(playerId: number, row: number): void {
    removedRow.current = row;
    onRemove(playerId);
  }
  return (
    <section className={styles.players} aria-label={label}>
      <div className={styles.playersHead}>
        <h2>Players</h2>
        <Button aria-expanded={editing} onPress={onToggle}>
          {editing ? "Done" : "Change minutes"}
        </Button>
      </div>
      {editing ? (
        <>
          <ul ref={list} className={styles.editList} aria-label="Players on the team">
            {boardOrder(roster).map((id, row) => {
              const slot = roster.slots.find((s) => s.playerId === id);
              if (slot === undefined) return null;
              const name = nameOf(index, id);
              const delta = roster.note.deltas[id];
              return (
                <li key={id} className={styles.editRow}>
                  <span className={styles.editName}>{nameCell(id, index, shared)}</span>
                  <span className={styles.editMinutes}>
                    {plain(slot.minutes, 1)}
                    {delta === undefined ? null : <span className={styles.delta}> {signed(delta, 1)}</span>}
                  </span>
                  <span className={styles.editRemove}>
                    <Button onPress={() => remove(id, row)} aria-label={`Remove ${name}`}>
                      Remove
                    </Button>
                  </span>
                  <div
                    className={styles.editSlider}
                    // Capture, so a run of keys on any slider is closed before this press moves a value.
                    onPointerDownCapture={endRun}
                    onKeyDownCapture={() => (byKey.current = true)}
                    onBlur={(e) => {
                      // Leaving the slider closes a run of arrow keys, which is one undo step.
                      if (!e.currentTarget.contains(e.relatedTarget) && byKey.current) endRun();
                    }}
                  >
                    <MinutesSlider
                      playerName={name}
                      minutes={slot.minutes}
                      hideHead
                      onChange={(m) => onMinutes(id, m)}
                      onChangeEnd={() => {
                        // Each arrow press ends a slider's step; a run of presses is only closed on leaving.
                        if (!byKey.current) onMinutesEnd();
                      }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
          {Math.abs(total - TEAM_MINUTES) < 0.05 ? (
            <p className={styles.note}>Everyone else shares the difference, so the team stays at {TEAM_MINUTES}.</p>
          ) : null}
        </>
      ) : (
        <MinutesTable
          roster={roster}
          index={index}
          answer={answer}
          working={working}
          shared={shared}
        />
      )}
    </section>
  );
}

interface TableProps {
  readonly roster: RosterState;
  readonly index: FileIndex;
  readonly answer: TeamAnswer | null;
  readonly working: boolean;
  readonly shared: ReadonlySet<string>;
}

/**
 * What a row says when it has no number: "counted as 0" when the answer lists this player with no
 * rating, and "no numbers yet" otherwise.
 */
function missingText(entry: TeamAnswer["players"][number] | undefined, answered: boolean): string {
  if (answered && entry !== undefined && entry.impact === null) return "No rating, counted as 0";
  return "No numbers yet";
}

/** The table, most minutes first. Each row's impact and range come from the answer. */
function MinutesTable({ roster, index, answer, working, shared }: TableProps) {
  const sorted = [...roster.slots].sort((a, b) => b.minutes - a.minutes);
  const estimates = answer?.players.flatMap((p) => (p.impact === null ? [] : [p.impact.lo, p.impact.hi])) ?? [];
  const domain = niceDomain([0, ...estimates]);
  const rows: RangeRow[] = sorted.map((slot) => {
    const entry = answer?.players.find((p) => p.playerId === slot.playerId);
    const impact = entry?.impact ?? null;
    const missing = missingText(entry, answer !== null);
    return {
      key: String(slot.playerId),
      cells: {
        pos: positionCell(index.playerById.get(slot.playerId)?.pos ?? null),
        player: nameCell(slot.playerId, index, shared),
        minutes: plain(slot.minutes, 1),
        impact: impact === null ? (answer === null ? "" : "no rating") : signed(impact.point, 1),
      },
      range: impact,
      missingText: missing,
    };
  });
  return (
    // The caption names the table for screen readers; it is not drawn, the heading above says it.
    <div className={working ? `${styles.minutesTable} ${styles.dim}` : styles.minutesTable}>
      <RangeTable
        caption="Players, most minutes first"
        columns={COLUMNS}
        rows={rows}
        range={{ domain, format: (x) => signed(x, 1), label: "Likely range per 100 possessions", reference: 0 }}
      />
    </div>
  );
}
