"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { Court, MagnetTable, Tray, useBoard } from "@/components/board";
import type { Board, Placement } from "@/components/board";
import {
  Answer,
  Columns,
  PageHead,
  Panel,
  ShareButton,
  WithData,
} from "@/components/pages/frame";
import { Button } from "@/components/ui/Button";
import { DroppedNote, type DroppedItem } from "@/components/ui/DroppedNote";
import { LoadState } from "@/components/ui/LoadState";
import { PlayerPicker } from "@/components/ui/PlayerPicker";
import { TeamPicker } from "@/components/ui/TeamPicker";
import { TestNote } from "@/components/ui/TestNote";
import { cityName } from "@/components/ui/teamCity";
import type { PageSource } from "@/lib/results/source";
import type { TeamAnswer } from "@/lib/results/types";
import { type AnswerState, useAnswer } from "@/lib/results/useAnswer";
import { type TeamState, decodeTeam, encodeTeam } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";
import {
  BENCH,
  FLOOR,
  type RosterState,
  ZONES,
  addStep,
  floorIds,
  isRealRoster,
  moveStep,
  removeStep,
  untouched,
} from "@/components/pages/team/rosterState";
import { PlayersSection } from "@/components/pages/team/PlayersSection";
import { type DragState, dragEnd, dragTick } from "@/components/pages/team/minutesDrag";
import { TeamFigures } from "@/components/pages/team/TeamFigures";
import {
  type FileIndex,
  type TeamFiles,
  boardPlayers,
  loadTeamFiles,
  indexFiles,
  knownIds,
  nameOf,
  openingState,
  ownMinutes,
  pickerPlayers,
  teamOptions,
  teamStateFor,
  rosterOf,
} from "@/components/pages/team/teamFiles";

import styles from "./TeamPage.module.css";

export interface TeamPageProps {
  /** Where the files and the answers come from: the site's source, or the sample source on test pages. */
  readonly source: PageSource;
}

/** The Add player button's id, so focus can be sent to it from the players list. */
const ADD_PLAYER_ID = "team-add-player";

/** The team builder: the court with its bench, the rating beside it, and the players below. */
export function TeamPage({ source }: TeamPageProps) {
  return (
    <WithData load={() => loadTeamFiles(source)} loadKey="team-files" minHeight={640}>
      {(files) => <TeamLink files={files} source={source} />}
    </WithData>
  );
}

/** Reads the address once the files are in, and passes the state it holds to the page. */
function TeamLink({ files, source }: { readonly files: TeamFiles; readonly source: PageSource }) {
  const known = useMemo(() => knownIds(files), [files]);
  const index = useMemo(() => indexFiles(files), [files]);
  const link = useLinkState(decodeTeam, encodeTeam, known);
  const opening = useMemo(() => openingState(files, link.initial), [files, link.initial]);
  if (opening === undefined) {
    return (
      <LoadState state="empty" title="No team to show" text="The data has no teams to build with." plain />
    );
  }
  const dropped: DroppedItem[] = link.dropped.map((d) => ({
    text: d.text,
    playerName: d.playerId === null ? undefined : nameOf(index, d.playerId),
  }));
  return (
    <TeamBody
      key={link.epoch}
      files={files}
      source={source}
      opening={opening}
      dropped={dropped}
      write={link.write}
    />
  );
}

/** The state as the address holds it: the team, the roster, and who is on the floor. */
function toTeamState(state: RosterState): TeamState {
  return { team: state.team, season: null, slots: [...state.slots], floor: floorIds(state) };
}

/**
 * The answer to show: the ready one, or the last one still on screen while a new one is worked out,
 * but only when that one was for this same team. Another team's numbers are never kept on screen.
 */
function answerValue(state: AnswerState<TeamAnswer>, team: number): TeamAnswer | null {
  if (state.status === "ready") return state.value;
  if (state.status === "working" && state.previous !== null && state.previous.key.startsWith(`${team}|`)) {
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

/** The roster the page has now, and the history of it: one entry per change, for Undo. */
interface Log {
  readonly current: RosterState;
  readonly past: readonly RosterState[];
}

interface BodyProps {
  readonly files: TeamFiles;
  readonly source: PageSource;
  readonly opening: RosterState;
  readonly dropped: readonly DroppedItem[];
  readonly write: (state: TeamState) => void;
}

function TeamBody({ files, source, opening, dropped, write }: BodyProps) {
  const index: FileIndex = useMemo(() => indexFiles(files), [files]);
  const players = useMemo(() => boardPlayers(files.players.players), [files]);
  const [log, setLog] = useState<Log>({ current: opening, past: [] });
  // The newest log, updated at once by every change, so two changes in one event both count.
  const latest = useRef<Log>(log);
  // Where the minutes drag in progress began: a drag is one undo step, however many ticks it has.
  const dragRef = useRef<DragState>({ from: null, last: null });
  // Whose minutes that drag moves: another player's slider starts a step of its own.
  const dragPlayer = useRef<number | null>(null);
  // Whether a drag is open, so Undo is on while it is: its ticks are not in the history yet.
  const [dragging, setDragging] = useState(false);
  // Only a change the reader made is written to the address; the first draw is not.
  const edited = useRef(false);
  const [picking, setPicking] = useState<{ readonly spot: number | null } | null>(null);
  const [choosingTeam, setChoosingTeam] = useState(false);
  const [editing, setEditing] = useState(false);
  // The player the picker just put on an empty place: the picker's close gives focus back to its
  // trigger, which is gone once the place is filled, so focus goes to the new magnet after the render.
  const focusAdded = useRef<number | null>(null);
  useEffect(() => {
    const id = focusAdded.current;
    if (id === null) return;
    focusAdded.current = null;
    document.querySelector<HTMLElement>(`[data-player="${id}"]`)?.focus({ preventScroll: true });
  });

  const board = useBoard(ZONES, opening.placement, players);
  const current = log.current;
  const team = index.teamById.get(current.team);

  function publish(next: Log): void {
    latest.current = next;
    setLog(next);
    edited.current = true;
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
    const step = addStep(latest.current.current, playerId, ownMinutes(files, playerId), spot, nameOf(index, playerId));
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

  function changeTeam(teamId: number): void {
    const next = index.teamById.get(teamId);
    if (next === undefined) return;
    const roster = teamStateFor(files, next, rosterOf(next), []);
    record({
      ...roster,
      note: { message: `${next.city} ${next.name} are on the board, with the roster from ${files.teams.season}.`, deltas: {} },
    });
  }

  function reset(): void {
    if (team === undefined) return;
    const roster = teamStateFor(files, team, rosterOf(team), []);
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

  // The address follows every change the reader makes, held and written once the changes stop.
  useEffect(() => {
    if (edited.current) write(toTeamState(current));
  }, [current, write]);

  const teamState = toTeamState(current);
  const answer = useAnswer(
    (signal) => source.engine.team(teamState, signal),
    `${current.team}|${encodeTeam(teamState)}`,
  );
  const shown = answerValue(answer, current.team);
  const pickHeading =
    picking !== null && picking.spot !== null ? "Put a player on this place" : "Add a player to the bench";
  const onTeam = new Set(current.slots.map((s) => s.playerId));
  const isReal = team !== undefined && isRealRoster(current.slots, team);
  const isUntouched = team !== undefined && untouched(current, team);
  const undoOff = log.past.length === 0 && !dragging;
  const resetOff = isUntouched;
  const offWhy = offReason(undoOff, resetOff);
  const title =
    team === undefined ? "Team builder" : isReal ? `${cityName(team)}, ${files.teams.season}` : `${cityName(team)}, your version`;

  return (
    <>
      <PageHead
        title={title}
        note={`How good this group should be from here, not how it did in ${files.teams.season}.`}
        main={
          <Button id={ADD_PLAYER_ID} variant="main" onPress={() => setPicking({ spot: null })}>
            Add player
          </Button>
        }
      >
        <Button onPress={() => setChoosingTeam(true)}>Change team</Button>
        <ShareButton />
      </PageHead>
      {dropped.length === 0 ? null : (
        <div className={styles.dropped}>
          <DroppedNote items={dropped} />
        </div>
      )}
      <Columns>
        <div className={styles.court}>
          <MagnetTable
            zones={ZONES}
            players={players}
            board={boardView}
            label="Team on the board"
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
          <p className={styles.note}>
            Minutes decide the rating. Trading places with a magnet trades minutes too.
          </p>
        </div>
        <div className={styles.result}>
          <Panel label="Projected rating" busy={answer.status === "working"}>
            <Answer
              state={answer}
              nameOf={(id) => nameOf(index, id)}
              idle={<p>Choose a team to see the numbers.</p>}
              minHeight={0}
              canKeep={(key) => key.startsWith(`${current.team}|`)}
            >
              {(value) =>
                team === undefined ? null : (
                  <TeamFigures
                    answer={value}
                    team={team}
                    teams={files.teams}
                    field={files.field}
                    real={isReal}
                  />
                )
              }
            </Answer>
          </Panel>
        </div>
      </Columns>
      <PlayersSection
        roster={current}
        index={index}
        answer={shown}
        working={answer.status === "working"}
        editing={editing}
        onToggle={() => setEditing((on) => !on)}
        onMinutes={setMinutes}
        onMinutesEnd={endMinutes}
        onRemove={remove}
        focusAdd={() => document.getElementById(ADD_PLAYER_ID)?.focus()}
      />
      {shown === null ? null : (
        <div className={styles.testNote}>
          <TestNote tiers={shown.tiers} ratingFrom={files.meta.ratings.trainSeasons[0]}>
            The range covers how sure the ratings are and how far past projections missed.
          </TestNote>
        </div>
      )}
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
      <TeamPicker
        heading="Choose a team"
        teams={teamOptions(files.teams.teams)}
        current={current.team}
        isOpen={choosingTeam}
        onOpenChange={setChoosingTeam}
        onPick={changeTeam}
      />
    </>
  );
}
