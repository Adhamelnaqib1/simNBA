"use client";

import { type RefObject, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";

import { MarginHistogram } from "@/components/charts/MarginHistogram";
import { homeAwayShares } from "@/components/charts/shares";
import { Answer, Panel, PageHead, ShareButton, WithData } from "@/components/pages/frame";
import {
  type EditorKey,
  type Pair,
  type SeasonLoader,
  type SimOpenings,
  type Views,
  isStale,
  nextSeed,
  openSimulator,
  otherKey,
  pairOf,
  simDefaults,
  simStateOf,
  subjectOf,
} from "@/components/pages/games/simState";
import {
  fiveLines,
  homeNote,
  ratingYearsSentence,
  sideNames,
  type SidePlace,
  simCourtsSentence,
  simulatorTestSentence,
  unratedSentence,
} from "@/components/pages/games/words";
import { type EditorView, viewOf } from "@/components/pages/team/rosterState";
import { TeamEditor, type TeamEditorHandle } from "@/components/pages/team/TeamEditor";
import { type FileIndex, type Opening, type TeamFiles, indexFiles, knownIds, loadTeamFiles, nameOf } from "@/components/pages/team/teamFiles";
import { teamTitle } from "@/components/pages/team/teamWords";
import { Button } from "@/components/ui/Button";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { count, sharePercent } from "@/components/ui/format";
import { TestNote } from "@/components/ui/TestNote";
import { partialPbpLine } from "@/components/ui/words";
import { cityName } from "@/components/ui/teamCity";
import type { SimFile, SeasonTeam } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { SimAnswer } from "@/lib/results/types";
import { useAnswer } from "@/lib/results/useAnswer";
import { type KnownIds, type SimState, decodeSim, encodeSim } from "@/lib/state/url";
import { type LinkState, useLinkState } from "@/lib/state/useLinkState";

import styles from "./SimulatorPage.module.css";

const STALE_TEXT = "You changed something. Play again to see the new result.";
const IDLE_TEXT = "Press Play to see the games.";
const SWAPPED_TEXT = "Home and away swapped.";
const ANSWER_MIN_HEIGHT = 360;

/** The result as it was played: the sides it was played with, and the names those sides had then. */
interface Played {
  readonly state: SimState;
  readonly names: readonly [string, string];
}

/** The page's files, loaded before its address is read. */
interface Loaded {
  readonly files: TeamFiles;
  /** Every season with a season file, newest first. */
  readonly seasons: readonly string[];
  readonly sim: SimFile;
}

/** The label a side has in the page: the place of its team and its year, or the plain side name. */
function placeOf(view: EditorView): SidePlace | null {
  if (view.team === undefined) return null;
  return { city: view.team.city, name: view.team.name, id: view.state.team, season: view.state.season };
}

/** The two sides' names for a pair of editors; plain words only while a team is still missing. */
function namesOf(pair: Pair): readonly [string, string] {
  const home = placeOf(pair.home);
  const away = placeOf(pair.away);
  if (home === null || away === null) return ["Home", "Away"];
  return sideNames(home, away);
}

/** The title's line about the home side, named as the labels name it. */
function homeNoteOf(pair: Pair, homeName: string): string {
  const home = placeOf(pair.home);
  const away = placeOf(pair.away);
  if (home === null || away === null) return `${homeName} plays at home.`;
  return homeNote(home, away, homeName);
}

/** Each side's title as the team builder names a team: "Miami, 2012-13", or "your version" once edited. */
function titleOf(view: EditorView, side: string): string {
  if (view.team === undefined) return side;
  return teamTitle(cityName(view.team), view.state.season, view.real);
}

/** The teams of one season, from its season file: what the editors' pickers and openings read. */
function seasonTeamsOf(source: PageSource): SeasonLoader {
  return async (season) => [...(await source.data.loadSeason(season)).teams];
}

/** Where the page starts: both editors' views, and the games the link asks to play at once. */
interface Start {
  readonly views: Views;
  readonly played: Played | null;
}

/** Both sides from their openings, and the games played at once when the link names both teams. */
function startOf(openings: SimOpenings, link: SimState, names: (pair: Pair) => readonly [string, string]): Start {
  const views: Views = {
    first: viewOf(openings.home.roster, openings.home.teams),
    second: viewOf(openings.away.roster, openings.away.teams),
  };
  const linkedBoth = link.home.team !== null && link.away.team !== null;
  if (!linkedBoth) return { views, played: null };
  const pair = pairOf(views, "first");
  const state = simStateOf(pair, link.seed);
  return { views, played: { state, names: names(pair) } };
}

export interface SimulatorPageProps {
  readonly source: PageSource;
}

/** The simulator: two team editors, each with its own team of any year, and the games those two play. */
export function SimulatorPage({ source }: SimulatorPageProps) {
  const load = useMemo(
    () =>
      async (): Promise<Loaded> => {
        const [files, index, sim] = await Promise.all([
          loadTeamFiles(source),
          source.data.loadSeasonIndex(),
          source.data.loadSim(),
        ]);
        return { files, seasons: index.seasons, sim };
      },
    [source],
  );
  return (
    <WithData load={load} loadKey="simulator" minHeight={480}>
      {(loaded) => <SimulatorLink loaded={loaded} source={source} />}
    </WithData>
  );
}

/** Reads the address once the files are in, then opens both sides of it. */
function SimulatorLink({ loaded, source }: { readonly loaded: Loaded; readonly source: PageSource }) {
  const { files, seasons } = loaded;
  const known = useMemo<KnownIds>(() => knownIds(files, seasons), [files, seasons]);
  const link = useLinkState(decodeSim, encodeSim, known);
  const loadTeams = useMemo(() => seasonTeamsOf(source), [source]);
  const defaults = useMemo(() => simDefaults(files), [files]);
  return (
    <WithData
      load={async (): Promise<SimOpenings> => {
        if (defaults === undefined) throw new Error("The data has fewer than two teams to simulate.");
        return openSimulator(files, link.initial, defaults, loadTeams);
      }}
      loadKey={`opening-${link.epoch}`}
      minHeight={480}
    >
      {(openings) => (
        <SimulatorBody
          key={link.epoch}
          loaded={loaded}
          source={source}
          loadTeams={loadTeams}
          openings={openings}
          link={link}
        />
      )}
    </WithData>
  );
}

interface BodyProps {
  readonly loaded: Loaded;
  readonly source: PageSource;
  readonly loadTeams: SeasonLoader;
  readonly openings: SimOpenings;
  readonly link: LinkState<SimState>;
}

/** The page once both sides are open. Remounted when the address changes from outside. */
function SimulatorBody({ loaded, source, loadTeams, openings, link }: BodyProps) {
  const { files, seasons, sim } = loaded;
  const index: FileIndex = useMemo(() => indexFiles(files), [files]);
  const [start] = useState<Start>(() => startOf(openings, link.initial, namesOf));
  const [views, setViews] = useState<Views>(start.views);
  const [homeKey, setHomeKey] = useState<EditorKey>("first");
  const [seed, setSeed] = useState<number>(link.initial.seed);
  const [played, setPlayed] = useState<Played | null>(start.played);
  const [note, setNote] = useState("");
  const resultRef = useRef<HTMLDivElement>(null);
  const firstEditor = useRef<TeamEditorHandle>(null);
  const secondEditor = useRef<TeamEditorHandle>(null);
  const firstAdd = useId();
  const secondAdd = useId();

  const pair = pairOf(views, homeKey);
  const [homeName, awayName] = namesOf(pair);
  const state = useMemo(() => simStateOf(pairOf(views, homeKey), seed), [views, homeKey, seed]);

  // The address follows the state: both sides and both years, after every change.
  const { write } = link;
  useEffect(() => {
    write(state);
  }, [write, state]);

  const onFirstChange = useCallback((next: EditorView): void => setViews((prev) => ({ ...prev, first: next })), []);
  const onSecondChange = useCallback((next: EditorView): void => setViews((prev) => ({ ...prev, second: next })), []);

  const nameOfId = (id: number): string => nameOf(index, id);
  const shownNames = played === null ? ([homeName, awayName] as const) : played.names;
  const [shownHome, shownAway] = shownNames;
  const stale = played !== null && isStale(played.state, state);
  const key = played === null ? "" : `${subjectOf(played.state)}|${encodeSim(played.state)}`;
  const ask = played === null ? null : (signal: AbortSignal) => source.engine.simulate(played.state, signal);
  const answer = useAnswer(ask, key);
  const subject = subjectOf(played === null ? state : played.state);

  // Play again removes its own button, so the focus is moved to the new result once it is drawn. Every
  // run sets this anew: a Play again that ended with no result must not move the focus of a later Play.
  const focusResult = useRef(false);
  function playNow(next: SimState, moveFocus = false): void {
    focusResult.current = moveFocus;
    setPlayed({ state: next, names: namesOf(pair) });
    revealResult(resultRef.current);
  }
  useEffect(() => {
    if (!focusResult.current || answer.status !== "ready") return;
    focusResult.current = false;
    resultRef.current?.querySelector<HTMLElement>("h2")?.focus();
  }, [answer.status]);

  function swap(): void {
    setHomeKey(otherKey(homeKey));
    setNote(SWAPPED_TEXT);
  }

  function newGames(): void {
    const next = nextSeed(seed);
    setSeed(next);
    playNow(simStateOf(pair, next));
  }

  // The editor on the home side comes first on the page: a swap only changes this order, so each editor keeps its state.
  const order: readonly EditorKey[] = homeKey === "first" ? ["first", "second"] : ["second", "first"];
  const sideOf = (key: EditorKey): "Home" | "Away" => (key === homeKey ? "Home" : "Away");
  const openingOf = (key: EditorKey): Opening => (key === "first" ? openings.home : openings.away);
  const droppedItems = [
    ...link.dropped.map((d) => ({
      text: d.text,
      playerName: d.playerId === null ? undefined : nameOfId(d.playerId),
    })),
    ...openings.home.dropped.map((text) => ({ text })),
    ...openings.away.dropped.map((text) => ({ text })),
  ];

  const partial = partialPbpLine([state.home.season, state.away.season]);
  return (
    <div className={styles.page}>
      <PageHead title={`${homeName} against ${awayName}`} note={homeNoteOf(pair, homeName)}>
        <div className={styles.actions}>
          <Button onPress={swap}>Swap home and away</Button>
          <ShareButton />
          <Button variant="main" onPress={() => playNow(state)}>
            {`Play ${count(sim.sims)} games`}
          </Button>
        </div>
      </PageHead>
      <DroppedNote items={droppedItems} />
      <div className={styles.sides}>
        {order.map((key) => (
          <EditorSide
            key={key}
            side={sideOf(key)}
            name={`${sideOf(key)} team`}
            addId={key === "first" ? firstAdd : secondAdd}
            handle={key === "first" ? firstEditor : secondEditor}
            view={views[key]}
            files={files}
            seasons={seasons}
            loadTeams={loadTeams}
            source={source}
            opening={openingOf(key)}
            onChange={key === "first" ? onFirstChange : onSecondChange}
          />
        ))}
      </div>
      <p className={styles.quiet}>{ratingYearsSentence()}</p>
      <p className={styles.quiet}>{simCourtsSentence()}</p>
      {partial === null ? null : <p className={styles.quiet}>{partial}</p>}
      {/* Always mounted, so a screen reader hears the sentence when it appears; empty it takes no room. */}
      <p role="status" className={styles.note}>{note}</p>
      <div ref={resultRef}>
        <Panel label="Simulated games" busy={answer.status === "working"}>
          {stale ? (
            <div className={styles.staleRow}>
              <p className={styles.staleText}>{STALE_TEXT}</p>
              <Button onPress={() => playNow(state, true)}>Play again</Button>
            </div>
          ) : null}
          <Answer
            state={answer}
            nameOf={nameOfId}
            sideName={(side) => (side === "home" ? shownHome : shownAway)}
            idle={
              <div className={styles.idle}>
                <p>{IDLE_TEXT}</p>
                <Button variant="main" onPress={() => playNow(state, true)}>
                  {`Play ${count(sim.sims)} games`}
                </Button>
              </div>
            }
            minHeight={ANSWER_MIN_HEIGHT}
            canKeep={(k) => k.startsWith(`${subject}|`)}
            announceFirst
          >
            {(value) => (
              <Result
                answer={value}
                homeName={shownHome}
                awayName={shownAway}
                nameOf={nameOfId}
                stale={stale}
                testSentence={simulatorTestSentence(loaded.files.meta.tests)}
                onNewGames={newGames}
              />
            )}
          </Answer>
        </Panel>
      </div>
      {answer.status === "ready" ? (
        <TestNote tiers={answer.value.tiers} ratingFrom={loaded.files.meta.ratings.trainSeasons[0]} />
      ) : null}
    </div>
  );
}

interface EditorSideProps {
  readonly side: "Home" | "Away";
  readonly name: string;
  readonly addId: string;
  readonly handle: RefObject<TeamEditorHandle | null>;
  readonly view: EditorView;
  readonly files: TeamFiles;
  readonly seasons: readonly string[];
  readonly loadTeams: (season: string) => Promise<readonly SeasonTeam[]>;
  readonly source: PageSource;
  readonly opening: Opening;
  readonly onChange: (view: EditorView) => void;
}

/** One side: its heading and buttons, then its team editor with its own board and minutes. */
function EditorSide({ side, name, addId, handle, view, files, seasons, loadTeams, source, opening, onChange }: EditorSideProps) {
  const headingId = useId();
  return (
    <div
      role="group"
      aria-labelledby={headingId}
      className={side === "Home" ? styles.side : `${styles.side} ${styles.away}`}
    >
      <div className={styles.head}>
        <h2 id={headingId} className={styles.sideWord}>{side}</h2>
        <p className={styles.title}>{titleOf(view, side)}</p>
        <div className={styles.buttons}>
          <Button onPress={() => handle.current?.changeTeam()}>Change team</Button>
          <Button id={addId} onPress={() => handle.current?.addPlayer()}>
            Add player
          </Button>
        </div>
      </div>
      <TeamEditor
        name={name}
        addId={addId}
        handle={handle}
        source={source}
        files={files}
        seasons={seasons}
        loadTeams={loadTeams}
        opening={opening}
        onChange={onChange}
      />
    </div>
  );
}

/** Reveals the result when a run starts from the page, so a far-down panel does not look unanswered. */
function revealResult(panel: HTMLElement | null): void {
  if (panel === null) return;
  const box = panel.getBoundingClientRect();
  if (box.top < window.innerHeight && box.bottom > 0) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  panel.scrollIntoView({ block: "start", behavior: reduced ? "auto" : "smooth" });
}

interface ResultProps {
  readonly answer: SimAnswer;
  readonly homeName: string;
  readonly awayName: string;
  readonly nameOf: (id: number) => string;
  readonly stale: boolean;
  /** The one sentence on how the simulator tested, or null when the tests rows are not there. */
  readonly testSentence: string | null;
  readonly onNewGames: () => void;
}

/** The result: who wins, how sure, the margins, and the quiet facts. */
function Result({ answer, homeName, awayName, nameOf, stale, testSentence, onNewGames }: ResultProps) {
  const { homeWins, margin } = answer;
  const unrated = unratedSentence(answer.unrated.map(nameOf));
  return (
    <div className={stale ? `${styles.result} ${styles.stale}` : styles.result}>
      <h2 className={styles.winner} tabIndex={-1}>{`${homeName} win chance`}</h2>
      <p className={styles.share}>{homeAwayShares(homeWins.point).home}</p>
      <p>{`Usually between ${sharePercent(homeWins.lo)} and ${sharePercent(homeWins.hi)} if you play them all again.`}</p>
      <p>{`${awayName} wins ${homeAwayShares(homeWins.point).away}.`}</p>
      <MarginHistogram
        margins={answer.margins}
        homeName={homeName}
        awayName={awayName}
        margin={margin}
        homeWins={homeWins}
      />
      {fiveLines(
        { name: homeName, sampled: answer.lineups.home === "sampled" },
        { name: awayName, sampled: answer.lineups.away === "sampled" },
      ).map((line) => (
        <p key={line} className={styles.quiet}>{line}</p>
      ))}
      {testSentence === null ? null : <p className={styles.quiet}>{testSentence}</p>}
      {unrated === null ? null : <p className={styles.quiet}>{unrated}</p>}
      <p className={styles.quiet}>{`Seed ${answer.seed}: the same link gives the same games.`}</p>
      <Button onPress={onNewGames}>New games</Button>
    </div>
  );
}
