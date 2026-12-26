"use client";

import { type ReactNode, type Ref, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";

import { Court, MagnetTable, Tray, useBoard } from "@/components/board";
import type { Board, Placement } from "@/components/board";
import { Columns } from "@/components/pages/frame";
import { Button } from "@/components/ui/Button";
import { PlayerPicker } from "@/components/ui/PlayerPicker";
import { TeamYearPicker } from "@/components/ui/TeamYearPicker";
import type { TeamPickerTeam } from "@/components/ui/TeamPicker";
import { teamOptions } from "@/components/pages/team/teamFiles";
import type { PageSource } from "@/lib/results/source";
import type { SeasonTeam } from "@/lib/data/types";
import type { TeamAnswer } from "@/lib/results/types";
import { type AnswerState, useAnswer } from "@/lib/results/useAnswer";
import { encodeTeam } from "@/lib/state/url";
import {
  BENCH,
  FLOOR,
  type EditorView,
  type RosterState,
  ZONES,
  addStep,
  answerPrefix,
  moveStep,
  removeStep,
  sameRoster,
  viewOf,
} from "@/components/pages/team/rosterState";
import { dialogHeading } from "@/components/pages/team/teamWords";
import { PlayersSection, playersName } from "@/components/pages/team/PlayersSection";
import { type DragState, dragEnd, dragTick } from "@/components/pages/team/minutesDrag";
import {
  type FileIndex,
  type Opening,
  type TeamFiles,
  boardPlayers,
  indexFiles,
  nameOf,
  ownMinutes,
  pickerPlayers,
  rosterOf,
  teamStateFor,
} from "@/components/pages/team/teamFiles";

import styles from "./TeamPage.module.css";

/** No teams yet for a season: one shared empty list, so the editor's effects see the same value each render. */
const NO_TEAMS: readonly SeasonTeam[] = [];

/** What a page's own buttons ask of the editor: the Add player and Change team buttons live in the page's head. */
export interface TeamEditorHandle {
  /** Opens the player picker: for the bench, or for the place a press on an empty place names. */
  addPlayer(): void;
  /** Opens the choice of team and season. */
  changeTeam(): void;
}

/** What a result beside the editor is drawn from: the answer, the answer on screen, and the team's view. */
export interface ResultView {
  readonly answer: AnswerState<TeamAnswer>;
  /** The answer on screen: ready, or the last one still shown while a new one is worked out. */
  readonly shown: TeamAnswer | null;
  readonly view: EditorView;
}

export interface TeamEditorProps {
  /**
   * Who this editor is, for screen readers: "Team", or "Home team" beside another editor. A name that
   * ends in " team" also names the side in the picker dialogs' headings: "Home team" gives "Choose a
   * team, home". Any other name leaves the headings as they are.
   */
  readonly name: string;
  /** The id of the page's Add player button, so focus can return to it. Each editor on a page has its own. */
  readonly addId: string;
  /** Lets the page's buttons open the editor's pickers. */
  readonly handle?: Ref<TeamEditorHandle>;
  /** Where the rating answers come from. */
  readonly source: PageSource;
  /** The players, the newest teams, the field and the meta: what the editor reads. */
  readonly files: TeamFiles;
  /** Every season a team can be from, newest first. */
  readonly seasons: readonly string[];
  /** The teams of one season, from its season file. */
  readonly loadTeams: (season: string) => Promise<readonly SeasonTeam[]>;
  /**
   * Where the editor starts: the roster, and the teams of its season. A page that wants to replace
   * the whole state from outside remounts the editor with a new `key` and a new opening.
   */
  readonly opening: Opening;
  /**
   * Called when the roster changes (the team, the season, the minutes or a place), never for the
   * first draw and never for a dialog opening or a season's teams loading. A new function on a later
   * render is not called again for the same roster, since the roster is what is compared.
   */
  readonly onChange?: (view: EditorView) => void;
  /** Drawn beside the court: the page's own result. Without it the editor is the court alone. */
  readonly result?: (result: ResultView) => ReactNode;
  /** Drawn under the players: for example the note on the rating's test. */
  readonly below?: (result: ResultView) => ReactNode;
}

/** The answer to show: the ready one, or the last one still on screen while a new one is worked out,
 * but only when that one was for this same team and season. Other numbers are never kept on screen. */
function answerValue(state: AnswerState<TeamAnswer>, prefix: string): TeamAnswer | null {
  if (state.status === "ready") return state.value;
  if (state.status === "working" && state.previous !== null && state.previous.key.startsWith(prefix)) {
    return state.previous.value;
  }
  return null;
}

/** One sentence on why Undo or Reset is off, or null when both can be pressed. */
function offReason(undoOff: boolean, resetOff: boolean): string | null {
  if (undoOff && resetOff) return "Nothing to take back, and the team is already its real roster.";
  if (undoOff) return "Nothing to take back yet.";
  if (resetOff) return "The team is already its real roster.";
  return null;
}

/** The roster the editor has now, and the history of it: one entry per change, for Undo. */
interface Log {
  readonly current: RosterState;
  readonly past: readonly RosterState[];
}

/**
 * A team editor: the court with its bench, the players below it, and the choice of team and season.
 * It holds its own board and its own undo history, so two can stand on one page. Ids come from
 * useId, never fixed, and the pure rules are in rosterState.ts.
 *
 * The minutes of an added player come from the editor's season first (ownMinutes); see that function.
 *
 * A page seeds its first state with `opening`: openingOfView(view) rebuilds an editor from the last
 * view it reported. Two editors that swap places by React key keep their own undo history, since the
 * history lives in each editor. `loadTeams` must be stable between renders: a new one reloads the teams of the picker.
 *
 * An editor needs at least 450px of width. A page that shows two editors side by side stacks them
 * below that, so no range table is drawn in a narrower box.
 */
export function TeamEditor({
  name,
  addId,
  handle,
  source,
  files,
  seasons,
  loadTeams,
  opening,
  onChange,
  result,
  below,
}: TeamEditorProps) {
  const index: FileIndex = useMemo(() => indexFiles(files), [files]);
  const players = useMemo(() => boardPlayers(files.players.players), [files]);
  const [log, setLog] = useState<Log>({ current: opening.roster, past: [] });
  // The newest log, updated at once by every change, so two changes in one event both count.
  const latest = useRef<Log>(log);
  // Where the minutes drag in progress began: a drag is one undo step, however many ticks it has.
  const dragRef = useRef<DragState>({ from: null, last: null });
  // Whose minutes that drag moves: another player's slider starts a step of its own.
  const dragPlayer = useRef<number | null>(null);
  // Whether a drag is open, so Undo is on while it is: its ticks are not in the history yet.
  const [dragging, setDragging] = useState(false);
  // The roster last reported to the page. A change of it is reported; the first draw is not.
  const reported = useRef<RosterState>(opening.roster);
  const [picking, setPicking] = useState<{ readonly spot: number | null } | null>(null);
  const [choosingTeam, setChoosingTeam] = useState(false);
  const [editing, setEditing] = useState(false);
  // The teams of each season the editor has loaded: the team a change names is looked up here.
  const [seasonTeams, setSeasonTeams] = useState<Readonly<Record<string, readonly SeasonTeam[]>>>({
    [opening.roster.season]: opening.teams,
  });
  const rootRef = useRef<HTMLElement>(null);
  // The player the picker just put on an empty place: the picker's close gives focus back to its
  // trigger, which is gone once the place is filled, so focus goes to the new magnet after the render.
  const focusAdded = useRef<number | null>(null);
  useEffect(() => {
    const id = focusAdded.current;
    if (id === null) return;
    focusAdded.current = null;
    rootRef.current?.querySelector<HTMLElement>(`[data-player="${id}"]`)?.focus({ preventScroll: true });
  });

  const board = useBoard(ZONES, opening.roster.placement, players);
  const current = log.current;
  const teamsOfSeason = seasonTeams[current.season] ?? NO_TEAMS;
  const view = viewOf(current, teamsOfSeason);
  const team = view.team;

  function publish(next: Log): void {
    latest.current = next;
    setLog(next);
  }

  /** Sets the board to the roster and says the board's message aloud. */
  function announce(state: RosterState): void {
    board.replace(state.placement, state.note.message);
  }

  function record(next: RosterState): void {
    settleDrag();
    const before = latest.current;
    publish({ current: next, past: [...before.past, before.current] });
    announce(next);
  }

  /** A change that is not a step of its own: shown at once, not added to the history. */
  function live(next: RosterState): void {
    publish({ current: next, past: latest.current.past });
  }

  function refuse(reason: string): boolean {
    const now = latest.current.current;
    live({ ...now, note: { message: reason, deltas: {} } });
    board.replace(now.placement, reason);
    return false;
  }

  function addAt(playerId: number, spot: number | null): boolean {
    settleDrag();
    const now = latest.current.current;
    const seasonOf = seasonTeams[now.season] ?? [];
    const step = addStep(now, playerId, ownMinutes(files, playerId, seasonOf), spot, nameOf(index, playerId));
    if (!step.ok) return refuse(step.reason);
    record(step.state);
    return true;
  }

  function undo(): void {
    settleDrag();
    const { past } = latest.current;
    const previous = past[past.length - 1];
    if (previous === undefined) return;
    const restored = { ...previous, note: { message: "Took back the last change.", deltas: {} } };
    publish({ current: restored, past: past.slice(0, -1) });
    announce(restored);
  }

  /** Puts a team of a season on the board with its real roster. The picker has loaded that season. */
  function changeTeam(season: string, teamId: number): void {
    // The team and year already on the board change nothing: no new step, no new undo.
    if (current.team === teamId && current.season === season) return;
    const next = (seasonTeams[season] ?? []).find((t) => t.id === teamId);
    if (next === undefined) return;
    const roster = teamStateFor(files, season, next, rosterOf(next), []);
    record({
      ...roster,
      note: { message: `${next.city} ${next.name} are on the board, with the roster from ${season}.`, deltas: {} },
    });
  }

  function reset(): void {
    if (team === undefined) return;
    const roster = teamStateFor(files, current.season, team, rosterOf(team), []);
    record({ ...roster, note: { message: "The team is back to its real roster.", deltas: {} } });
  }

  function setMinutes(playerId: number, minutes: number): void {
    if (dragPlayer.current !== playerId) settleDrag();
    dragPlayer.current = playerId;
    const step = dragTick(dragRef.current, latest.current.current, playerId, minutes, nameOf(index, playerId));
    dragRef.current = step.drag;
    setDragging(true);
    live(step.next);
  }

  function endMinutes(): void {
    const ended = dragEnd(dragRef.current, latest.current.current);
    dragRef.current = ended.drag;
    setDragging(false);
    if (ended.undoTo === null) return;
    const now = latest.current.current;
    publish({ current: now, past: [...latest.current.past, ended.undoTo] });
    announce(now);
  }

  /**
   * A slider can move without a drag end (assistive technology sends only input events). Its open
   * drag is then stored as one step before any other change, so no change is lost or merged.
   */
  function settleDrag(): void {
    if (dragRef.current.from !== null) endMinutes();
  }

  function remove(playerId: number): void {
    record(removeStep(latest.current.current, playerId, nameOf(index, playerId)));
  }

  const boardView: Board = {
    placement: board.placement,
    move(move) {
      settleDrag();
      const step = moveStep(latest.current.current, move, (id) => nameOf(index, id));
      if (!step.ok) return refuse(step.reason);
      record(step.state);
      return true;
    },
    add(playerId, to) {
      return addAt(playerId, to.zone === FLOOR.id ? to.index : null);
    },
    replace(placement: Placement, message?: string) {
      const now = latest.current.current;
      const before = Object.values(now.placement).flat().filter((id) => id !== null).sort();
      const after = Object.values(placement).flat().filter((id) => id !== null).sort();
      if (before.length !== after.length || before.some((id, i) => id !== after[i])) return false;
      record({ ...now, placement, note: { message: message ?? "", deltas: {} } });
      return true;
    },
    undo,
    canUndo: log.past.length > 0 || dragging,
    message: board.message,
    serial: board.serial,
  };

  // Reported once per change of the roster, after the state has settled. Opening a dialog or loading
  // a season's teams does not change the roster, so it is not reported.
  useEffect(() => {
    if (sameRoster(reported.current, current)) return;
    reported.current = current;
    if (onChange !== undefined) onChange(viewOf(current, teamsOfSeason));
  }, [current, teamsOfSeason, onChange]);

  const answer = useAnswer(
    (signal) => source.engine.team(view.state, signal),
    `${answerPrefix(current)}${encodeTeam(view.state)}`,
  );
  const shown = answerValue(answer, answerPrefix(current));
  const pickHeading = dialogHeading(
    picking !== null && picking.spot !== null ? "Put a player on this place" : "Add a player to the bench",
    name,
  );
  const onTeam = new Set(current.slots.map((s) => s.playerId));
  const undoOff = log.past.length === 0 && !dragging;
  const resetOff = view.untouched;
  const offWhy = offReason(undoOff, resetOff);

  // The picker's teams, kept in the editor's state when they load, so a pick can read them.
  const loadPicker = useCallback(
    (season: string): Promise<readonly TeamPickerTeam[]> =>
      loadTeams(season).then((list) => {
        setSeasonTeams((previous) => ({ ...previous, [season]: list }));
        return teamOptions(list);
      }),
    [loadTeams, setSeasonTeams],
  );

  useImperativeHandle(
    handle,
    () => ({
      addPlayer: () => setPicking({ spot: null }),
      changeTeam: () => setChoosingTeam(true),
    }),
    [],
  );

  const court = (
    <div className={styles.court}>
      <MagnetTable
        zones={ZONES}
        players={players}
        board={boardView}
        label={`${name} on the board`}
        onEmptyPress={(place) => setPicking({ spot: place.index })}
      >
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <div className={styles.actions}>
        <div className={styles.controls}>
          {/* aria-disabled, not disabled: a press is guarded and the focus stays where it is. */}
          <Button aria-disabled={undoOff} onPress={() => (undoOff ? undefined : undo())}>
            Undo
          </Button>
          <Button aria-disabled={resetOff} onPress={() => (resetOff ? undefined : reset())}>
            Reset team
          </Button>
          {offWhy === null ? null : <span className={styles.hint}>{offWhy}</span>}
        </div>
        <p className={styles.message}>{current.note.message}</p>
      </div>
      <p className={styles.note}>Minutes decide the rating. Trading places with a magnet trades minutes too.</p>
    </div>
  );

  const resultView: ResultView = { answer, shown, view };

  return (
    <section ref={rootRef} aria-label={name} className={styles.editor}>
      {result === undefined ? court : <Columns>{court}{result(resultView)}</Columns>}
      <PlayersSection
        label={playersName(name)}
        roster={current}
        index={index}
        answer={shown}
        working={answer.status === "working"}
        editing={editing}
        onToggle={() => setEditing((on) => !on)}
        onMinutes={setMinutes}
        onMinutesEnd={endMinutes}
        onRemove={remove}
        focusAdd={() => document.getElementById(addId)?.focus()}
      />
      {below === undefined ? null : below(resultView)}
      <PlayerPicker
        heading={pickHeading}
        players={pickerPlayers(files.players.players, onTeam)}
        isOpen={picking !== null}
        onOpenChange={(open) => {
          if (!open) setPicking(null);
        }}
        onPick={(playerId) => {
          if (picking === null) return;
          const added = addAt(playerId, picking.spot);
          // Add player is still there after its pick, so focus goes back to it and the next can be added.
          if (added && picking.spot !== null) focusAdded.current = playerId;
        }}
      />
      <TeamYearPicker
        heading={dialogHeading("Choose a team", name)}
        seasons={seasons}
        current={{ season: current.season, team: current.team }}
        load={loadPicker}
        isOpen={choosingTeam}
        onOpenChange={setChoosingTeam}
        onPick={changeTeam}
      />
    </section>
  );
}
