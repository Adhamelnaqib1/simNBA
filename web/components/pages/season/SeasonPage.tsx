"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";

import { Answer, Panel, PageHead, ShareButton, WithData } from "@/components/pages/frame";
import { type FileIndex, type TeamFiles, indexFiles, loadTeamFiles, nameOf } from "@/components/pages/team/teamFiles";
import { type EditorView, viewOf } from "@/components/pages/team/rosterState";
import { TeamEditor, type TeamEditorHandle } from "@/components/pages/team/TeamEditor";
import { Button } from "@/components/ui/Button";
import { count } from "@/components/ui/format";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { LoadState } from "@/components/ui/LoadState";
import { cityName } from "@/components/ui/teamCity";
import { answerKey, isStale, nextSeed, otherUnrated, replacesFor, subjectKey } from "@/components/pages/season/seasonRules";
import { SeasonDetail } from "@/components/pages/season/SeasonDetail";
import { SeasonResult } from "@/components/pages/season/SeasonResult";
import { SeasonSetup } from "@/components/pages/season/SeasonSetup";
import { type SeasonStart, loadSeasonStart, seasonKnownIds, seasonTeamsOf } from "@/components/pages/season/seasonStart";
import { standingsOf, winBars } from "@/components/pages/season/seasonTable";
import { ratingsSentence, resultTitle, seasonNote, standingName } from "@/components/pages/season/seasonWords";
import { teamTitle } from "@/components/pages/team/teamWords";
import type { SeasonFile, SeasonIndex } from "@/lib/data/types";
import type { SeasonAnswer } from "@/lib/results/types";
import type { PageSource } from "@/lib/results/source";
import { type AnswerState, useAnswer } from "@/lib/results/useAnswer";
import { type Dropped, type SeasonState, decodeSeason, encodeSeason } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";

import styles from "./SeasonPage.module.css";

const STALE_TEXT = "You changed something. Play again to see the new result.";
const IDLE_TEXT = "Press Play to see the seasons.";
const ANSWER_MIN_HEIGHT = 360;
/** The built team's name when it has no team in its own season: a plain phrase, never a made-up team. */
const UNNAMED_TEAM = "Your team";
const PAGE_TITLE = "Season simulator";

/** The page's files, read before the address is looked at. */
interface PageFiles {
  readonly files: TeamFiles;
  readonly index: SeasonIndex;
}

/** A season file being read after a change of year. */
type YearLoad = { readonly status: "ready" } | { readonly status: "loading"; readonly season: string } | { readonly status: "failed"; readonly season: string };

/** Everything the page shows and changes. Only `setPage` changes it, so a late answer always sees the newest state. */
interface PageState {
  readonly view: EditorView;
  /** The season the team plays, and its file. */
  readonly playing: string;
  readonly file: SeasonFile;
  /** The team of `playing` the built team takes the place of. */
  readonly replaces: number;
  /** One sentence on a change the reader did not ask for, or "" when there is none. */
  readonly note: string;
  readonly seed: number;
  /** The state the last Play was run for, or null when no result is on screen. */
  readonly played: SeasonState | null;
  readonly year: YearLoad;
  /** True once the reader has changed something: only then is the address written. */
  readonly touched: boolean;
}

/** The state the address and the engine read, from the page's state. The floor only places players, so it is kept. */
function stateOf(page: Pick<PageState, "view" | "playing" | "replaces" | "seed">): SeasonState {
  const { state } = page.view;
  return {
    team: state.team,
    season: state.season,
    slots: state.slots,
    floor: state.floor,
    in: page.playing,
    replaces: page.replaces,
    seed: page.seed,
  };
}

/** The name of a team of a season as the page says it: city and name. */
function fullName(file: SeasonFile, teamId: number): string {
  const team = file.teams.find((t) => t.id === teamId);
  return team === undefined ? "" : `${team.city} ${team.name}`;
}

/**
 * The answer to show under the subject: the ready one, or the last good one of the same subject while
 * a new one is worked out. Null when there is none, as the answer frame would show none.
 */
function shownOf(answer: AnswerState<SeasonAnswer>, subject: string): SeasonAnswer | null {
  if (answer.status === "ready") return answer.value;
  if (answer.status === "working" && answer.previous !== null && answer.previous.key.startsWith(`${subject}|`)) {
    return answer.previous.value;
  }
  return null;
}

/** Reveals the result when a run starts from the page, so a far-down panel does not look unanswered. */
function revealResult(panel: HTMLElement | null): void {
  if (panel === null) return;
  const box = panel.getBoundingClientRect();
  if (box.top < window.innerHeight && box.bottom > 0) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  panel.scrollIntoView({ block: "start", behavior: reduced ? "auto" : "smooth" });
}

/** Loads the files the page reads before its address: the team files and the season index. */
async function loadPageFiles(source: PageSource): Promise<PageFiles> {
  const [files, index] = await Promise.all([loadTeamFiles(source), source.data.loadSeasonIndex()]);
  return { files, index };
}

/** The season simulator: a team built in any year, a season it plays, and the team of that year it replaces. */
export function SeasonPage({ source }: { readonly source: PageSource }) {
  return (
    <WithData load={() => loadPageFiles(source)} loadKey="season-files" minHeight={640}>
      {(page) => <SeasonLink page={page} source={source} />}
    </WithData>
  );
}

/** Reads the address once the files are in, then loads the linked season and shows the page. */
function SeasonLink({ page, source }: { readonly page: PageFiles; readonly source: PageSource }) {
  const { files, index } = page;
  const known = useMemo(() => seasonKnownIds(files, index.seasons), [files, index]);
  const link = useLinkState(decodeSeason, encodeSeason, known);
  return (
    <WithData load={() => loadSeasonStart(source, files, link.initial)} loadKey={`start-${link.epoch}`} minHeight={640}>
      {(start) =>
        start === undefined ? (
          <LoadState state="empty" title="No team to show" text="The data has no teams to build with." plain />
        ) : (
          <SeasonBody
            key={link.epoch}
            page={page}
            source={source}
            start={start}
            seed={link.initial.seed}
            dropped={[
              ...link.dropped,
              ...start.dropped.map((text): Dropped => ({ text, playerId: null })),
            ]}
            write={link.write}
          />
        )
      }
    </WithData>
  );
}

interface BodyProps {
  readonly page: PageFiles;
  readonly source: PageSource;
  readonly start: SeasonStart;
  readonly seed: number;
  readonly dropped: readonly Dropped[];
  readonly write: (state: SeasonState) => void;
}

/** The page around one team editor and one season: the choice, the Play button and the result. */
function SeasonBody({ page, source, start, seed, dropped, write }: BodyProps) {
  const { files, index } = page;
  const fileIndex: FileIndex = useMemo(() => indexFiles(files), [files]);
  const playersById = useMemo(() => new Map(files.players.players.map((p) => [p.id, p])), [files]);
  const loadTeams = useMemo(() => seasonTeamsOf(source), [source]);
  const editor = useRef<TeamEditorHandle>(null);
  const addId = useId();
  const resultRef = useRef<HTMLDivElement>(null);
  // Set by a Play that should move the focus to the new result once it is drawn.
  const focusResult = useRef(false);
  const yearRequest = useRef(0);
  const [state, setState] = useState<PageState>(() => ({
    view: viewOf(start.opening.roster, start.opening.teams),
    playing: start.playing,
    file: start.file,
    replaces: start.replaces,
    note: "",
    seed,
    played: null,
    year: { status: "ready" },
    touched: false,
  }));

  const current = stateOf(state);
  const stale = isStale(state.played, current);
  const subject = subjectKey(current);
  const played = state.played;
  const ask = played === null ? null : (signal: AbortSignal) => source.engine.season(played, signal);
  const key = played === null ? "" : `${subjectKey(played)}|${answerKey(played)}`;
  const answer = useAnswer(ask, key);

  // The address follows the choices the reader made; a page that only opened writes nothing.
  useEffect(() => {
    if (state.touched) write(stateOf(state));
  }, [state, write]);

  // Play again removes its own button, so the focus moves to the new result once it is drawn.
  useEffect(() => {
    if (!focusResult.current || answer.status !== "ready") return;
    focusResult.current = false;
    resultRef.current?.querySelector<HTMLElement>("h2")?.focus();
  }, [answer.status]);

  function playNow(next: SeasonState, moveFocus = false): void {
    focusResult.current = moveFocus;
    setState((prev) => ({ ...prev, played: next }));
    revealResult(resultRef.current);
  }

  /** The team editor changed: its new team, season or minutes. A result under another subject goes. */
  function editorChanged(next: EditorView): void {
    setState((prev) => {
      const after = stateOf({ ...prev, view: next });
      const keep = prev.played !== null && subjectKey(prev.played) === subjectKey(after);
      return { ...prev, view: next, played: keep ? prev.played : null, touched: true };
    });
  }

  /** Reads a season file for a new year. A late answer for a year left behind is ignored. */
  function loadYear(season: string): void {
    const request = ++yearRequest.current;
    setState((prev) => ({ ...prev, year: { status: "loading", season } }));
    source.data.loadSeason(season).then(
      (file) => {
        if (request !== yearRequest.current) return;
        setState((prev) => {
          // The team replaced is kept when its franchise played the new year; else the year's first team.
          const wanted = { id: prev.replaces, name: fullName(prev.file, prev.replaces) };
          const next = replacesFor(wanted, season, file.teams);
          return {
            ...prev,
            playing: season,
            file,
            replaces: next.replaces,
            note: next.sentence ?? "",
            year: { status: "ready" },
            played: null,
            touched: true,
          };
        });
      },
      () => {
        if (request !== yearRequest.current) return;
        setState((prev) => ({ ...prev, year: { status: "failed", season } }));
      },
    );
  }

  /** A year chosen while another is loading cancels that load: its late answer is then ignored. */
  function changeYear(season: string): void {
    if (season === state.playing) {
      yearRequest.current += 1;
      setState((prev) => ({ ...prev, year: { status: "ready" } }));
      return;
    }
    loadYear(season);
  }

  function retryYear(): void {
    if (state.year.status === "failed") loadYear(state.year.season);
  }

  function changeReplaces(teamId: number): void {
    setState((prev) => {
      if (prev.replaces === teamId) return prev;
      return { ...prev, replaces: teamId, note: "", played: null, touched: true };
    });
  }

  /** The same choices with the next seed: other seasons, the same team, year and replaced team. */
  function newGames(): void {
    focusResult.current = true;
    setState((prev) => {
      const seed = nextSeed(prev.seed);
      return { ...prev, seed, played: stateOf({ ...prev, seed }), touched: true };
    });
    revealResult(resultRef.current);
  }

  const builtTeam = state.view.team;
  const builtSeason = state.view.state.season;
  const city = builtTeam === undefined ? UNNAMED_TEAM : cityName(builtTeam);
  // The built team as the standings and the chart name it: its city and its season.
  const builtStanding = builtTeam === undefined ? UNNAMED_TEAM : standingName(city, builtSeason);
  const title = builtTeam === undefined ? PAGE_TITLE : teamTitle(city, builtSeason, state.view.real);
  const note = seasonNote(builtSeason, files.teams.season, files.teams.asOf, state.view.real);
  const ratingsLine = ratingsSentence(files.meta.ratings.testedThrough, files.meta.ratings.trainSeasons[1], index.seasons);
  const loading = state.year.status === "loading" ? state.year.season : null;
  const failed = state.year.status === "failed" ? state.year.season : null;
  // Play, Play again and New games wait while a year's teams load or have failed to load.
  const busy = loading !== null || failed !== null;
  const shown = shownOf(answer, subject);

  return (
    <>
      <PageHead
        title={title}
        note={note}
        main={
          <Button id={addId} variant="main" onPress={() => editor.current?.addPlayer()}>
            Add player
          </Button>
        }
      >
        <Button onPress={() => editor.current?.changeTeam()}>Change team</Button>
        <ShareButton />
      </PageHead>
      {dropped.length === 0 ? null : (
        <div className={styles.dropped}>
          <DroppedNote
            items={dropped.map((d) => ({
              text: d.text,
              playerName: d.playerId === null ? undefined : nameOf(fileIndex, d.playerId),
            }))}
          />
        </div>
      )}
      <TeamEditor
        name="Team"
        addId={addId}
        handle={editor}
        source={source}
        files={files}
        seasons={index.seasons}
        loadTeams={loadTeams}
        opening={start.opening}
        onChange={editorChanged}
        result={() => (
          <div className={styles.column}>
            <SeasonSetup
              seasons={index.seasons}
              playing={state.playing}
              teams={state.file.teams}
              replaces={state.replaces}
              loading={loading}
              failed={failed}
              note={state.note}
              playLabel={`Play ${count(index.model.sims)} seasons`}
              onYear={changeYear}
              onRetry={retryYear}
              onReplaces={changeReplaces}
              onPlay={() => playNow(current)}
            />
            <div ref={resultRef}>
              <Panel label="Season result" busy={answer.status === "working"}>
                {stale ? (
                  <div className={styles.staleRow}>
                    <p className={styles.staleText}>{STALE_TEXT}</p>
                    <Button isDisabled={busy} onPress={() => playNow(current, true)}>
                      Play again
                    </Button>
                  </div>
                ) : null}
                <Answer
                  state={answer}
                  nameOf={(id) => nameOf(fileIndex, id)}
                  idle={IDLE_TEXT}
                  minHeight={ANSWER_MIN_HEIGHT}
                  canKeep={(k) => k.startsWith(`${subject}|`)}
                  announceFirst
                >
                  {(value) => {
                    const row = value.table.findIndex((r) => r.built);
                    const builtRow = value.table[row];
                    // The engine always names the built team's row; a missing one is a bug, not a result to show.
                    if (builtRow === undefined) throw new RangeError("The season answer has no row for the built team.");
                    const replaced = state.file.teams[row];
                    return (
                      <div className={stale ? `${styles.resultBox} ${styles.stale}` : styles.resultBox}>
                        <SeasonResult
                          answer={value}
                          title={resultTitle(city, builtSeason, state.playing)}
                          chartName={builtStanding}
                          replacedCity={replaced === undefined ? "" : cityName(replaced)}
                          conf={builtRow.conf}
                          bars={winBars(value)}
                          record={builtRow.record}
                          ratingFrom={files.meta.ratings.trainSeasons[0]}
                          busy={busy}
                          onNewGames={newGames}
                        />
                      </div>
                    );
                  }}
                </Answer>
              </Panel>
            </div>
          </div>
        )}
        below={() =>
          shown === null ? null : (
            <div className={stale ? `${styles.detailBox} ${styles.stale}` : styles.detailBox}>
              <SeasonDetail
                answer={shown}
                tables={standingsOf(shown, state.file.teams, builtStanding)}
                unratedNames={shown.unrated.map((id) => nameOf(fileIndex, id))}
                opponentsUnrated={otherUnrated(state.file.teams, state.replaces, playersById)}
                playing={state.playing}
                builtSeason={builtSeason}
                real={state.view.real}
                currentSeason={files.teams.season}
                test={index.test}
                ratingsLine={ratingsLine}
              />
            </div>
          )
        }
      />
    </>
  );
}
