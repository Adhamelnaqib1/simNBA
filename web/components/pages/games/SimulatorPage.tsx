"use client";

import { type RefObject, useEffect, useMemo, useRef, useState } from "react";

import { type BoardPlayer, Court, MagnetTable, Tray, useBoard } from "@/components/board";
import { Answer, Columns, Panel, PageHead, ShareButton, WithData } from "@/components/pages/frame";
import { fitsWindow } from "@/components/pages/games/boardsFit";
import { type FirstVisit, firstVisitTeams } from "@/components/pages/games/firstVisit";
import { samePlacement } from "@/components/pages/games/placement";
import { type SimSide, simRule, simZones } from "@/components/pages/games/simBoard";
import {
  type SimLoaded,
  type SimPage,
  startSim,
  swapSides,
  withPlacement,
  withTeam,
} from "@/components/pages/games/simState";
import {
  courtsSentence,
  fiveLines,
  pageNames,
  sharedSentence,
  simulatorTestSentence,
  type TeamPlace,
  unratedSentence,
} from "@/components/pages/games/words";
import { MarginHistogram } from "@/components/charts/MarginHistogram";
import { Button } from "@/components/ui/Button";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { pageRosters } from "@/lib/state/pairRosters";
import { homeAwayShares } from "@/components/charts/shares";
import { count, sharePercent } from "@/components/ui/format";
import { TeamPicker } from "@/components/ui/TeamPicker";
import { TestNote } from "@/components/ui/TestNote";
import { cityName } from "@/components/ui/teamCity";
import type { FieldFile, Meta, PlayersFile, SimFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { SimAnswer } from "@/lib/results/types";
import { useAnswer } from "@/lib/results/useAnswer";
import { type KnownIds, type SimState, decodeSim, encodeSim } from "@/lib/state/url";
import { type LinkState, useLinkState } from "@/lib/state/useLinkState";

import styles from "./SimulatorPage.module.css";

const STALE_TEXT = "You changed something. Play again to see the new result.";
const IDLE_TEXT = "Press Play to see the games.";
const OTHER_SIDE_TEXT = "already on the other side";
const NO_TEAM_TEXT = "Choose both teams to see the games.";
/** The seed the page moves to when the reader asks for other games. */
const NEXT_SEED_STEP = 1;
const ANSWER_MIN_HEIGHT = 360;

interface Loaded extends SimLoaded {
  readonly field: FieldFile;
  readonly sim: SimFile;
  readonly meta: Meta;
}

/** A question is about one pair of teams: a result under the same pair may be shown dimmed. */
function subjectOf(state: SimState): string {
  return `${state.home.team ?? "none"}-${state.away.team ?? "none"}`;
}

function boardPlayers(players: PlayersFile): BoardPlayer[] {
  return players.players.map((p) => ({ id: p.id, name: p.name, pos: p.pos, rated: p.draw !== null }));
}

/** The line that says two players changed places and so swapped minutes, or nothing. */
function changeNote(before: SimPage, after: SimPage, nameOf: (id: number) => string): string {
  for (const side of ["home", "away"] as const) {
    const was = before.state[side].slots;
    const moved = after.state[side].slots.filter(
      (s) => was.find((w) => w.playerId === s.playerId)?.minutes !== s.minutes,
    );
    const [a, b] = moved;
    if (moved.length === 2 && a !== undefined && b !== undefined) {
      return `${nameOf(a.playerId)} and ${nameOf(b.playerId)} changed places, so their minutes swapped.`;
    }
  }
  return "";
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

/** Reveals the result when a run starts from the page, so a far-down panel does not look unanswered. */
function revealResult(panel: HTMLElement | null): void {
  if (panel === null) return;
  const box = panel.getBoundingClientRect();
  if (box.top < window.innerHeight && box.bottom > 0) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  panel.scrollIntoView({ block: "start", behavior: reduced ? "auto" : "smooth" });
}

/** The right-hand result: who wins, how sure, the margins, and the quiet facts. */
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

interface BoardProps {
  readonly loaded: Loaded;
  readonly source: PageSource;
  readonly link: LinkState<SimState>;
}

/** The page once its files are loaded. Remounted when the address changes from outside. */
function SimulatorBoard({ loaded, source, link }: BoardProps) {
  const defaults = useMemo<FirstVisit | null>(() => firstVisitTeams(loaded.field, loaded.teams), [loaded]);
  const [start] = useState(() => startSim(link.initial, loaded, defaults));
  const [page, setPage] = useState<SimPage>(start.page);
  const [played, setPlayed] = useState<SimState | null>(start.played);
  const [note, setNote] = useState("");
  const [picking, setPicking] = useState<SimSide | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const boardsRef = useRef<HTMLDivElement>(null);
  const pinnable = usePinnable(boardsRef);

  const teamName = (id: number | null): string => {
    const team = loaded.teams.teams.find((t) => t.id === id);
    return team === undefined ? "" : cityName(team);
  };
  const placeOf = (id: number | null): TeamPlace | null => loaded.teams.teams.find((t) => t.id === id) ?? null;
  // The result names the teams that played it, so a change of teams never renames an old result.
  const shown = played ?? page.state;
  const [shownHomeLabel, shownAwayLabel] = pageNames(placeOf(shown.home.team), placeOf(shown.away.team));
  const shownHome = shownHomeLabel || "Home";
  const shownAway = shownAwayLabel || "Away";
  const [homeLabel, awayLabel] = pageNames(placeOf(page.state.home.team), placeOf(page.state.away.team));
  const homeName = homeLabel || "Home";
  const awayName = awayLabel || "Away";
  const nameMap = useMemo(() => new Map(loaded.players.players.map((p) => [p.id, p.name] as const)), [loaded]);
  const nameOf = (id: number): string => nameMap.get(id) ?? `Player ${id}`;
  const zones = useMemo(() => simZones(homeName, awayName), [homeName, awayName]);
  const { home: homeTeam, away: awayTeam } = page.state;
  const sharedPlayers = useMemo(
    () => pageRosters(loaded.teams, loaded.players.players, homeTeam.team, awayTeam.team).shared,
    [loaded, homeTeam.team, awayTeam.team],
  );
  const sharedLine = sharedSentence(sharedPlayers, loaded.teams.season, nameOf, (id) => (id === homeTeam.team ? homeName : awayName));
  const [homeFloor, homeBench, awayFloor, awayBench] = zones;
  const players = useMemo(() => boardPlayers(loaded.players), [loaded]);
  const board = useBoard(zones, page.placement, players);

  // The address follows the state; the link writes it after a short quiet time.
  const { write } = link;
  useEffect(() => {
    write(page.state);
  }, [write, page.state]);

  // A move on the boards is the page's change: its minutes follow, and the page keeps the placement.
  // Changed during the draw (not in an effect), so the board and the page never disagree on screen.
  if (!samePlacement(board.placement, page.placement)) {
    const next = withPlacement(page, board.placement);
    setNote(changeNote(page, next, nameOf));
    setPage(next);
  }

  const key = played === null ? "" : `${subjectOf(played)}|${encodeSim(played)}`;
  const stale = played !== null && encodeSim(played) !== encodeSim(page.state);
  const ask = played === null ? null : (signal: AbortSignal) => source.engine.simulate(played, signal);
  const answer = useAnswer(ask, key);
  const subject = played === null ? subjectOf(page.state) : subjectOf(played);
  const bothChosen = page.state.home.team !== null && page.state.away.team !== null;

  function changeTeam(side: SimSide, teamId: number): void {
    // Picking the team already chosen changes nothing: the moves on the boards stay.
    if (page.state[side].team === teamId) return;
    const next = withTeam(page, side, teamId, loaded);
    setNote("");
    setPage(next);
    board.replace(next.placement, `The ${side} team is now ${teamName(teamId)}.`);
  }

  function swap(): void {
    const next = swapSides(page);
    setNote("");
    setPage(next);
    board.replace(next.placement, "Home and away swapped.");
  }

  // Play again removes its own button, so the focus is moved to the new result once it is drawn. Every
  // run sets this anew: a Play again that ended with no result must not move the focus of a later Play.
  const focusResult = useRef(false);
  function playNow(state: SimState, moveFocus = false): void {
    focusResult.current = moveFocus;
    setPlayed(state);
    revealResult(resultRef.current);
  }
  useEffect(() => {
    if (!focusResult.current || answer.status !== "ready") return;
    focusResult.current = false;
    resultRef.current?.querySelector<HTMLElement>("h2")?.focus();
  }, [answer.status]);

  function newGames(): void {
    const next: SimPage = { ...page, state: { ...page.state, seed: page.state.seed + NEXT_SEED_STEP } };
    setPage(next);
    playNow(next.state);
  }

  const heading = bothChosen ? `${homeName} against ${awayName}` : "Simulator";
  const sides = [
    { side: "home" as const, name: homeName, zones: [homeFloor, homeBench] as const },
    { side: "away" as const, name: awayName, zones: [awayFloor, awayBench] as const },
  ];

  return (
    <div className={styles.page}>
      <PageHead title={heading} note={bothChosen ? `${homeName} plays at home.` : NO_TEAM_TEXT}>
        <div className={styles.actions}>
          <Button onPress={swap}>Swap home and away</Button>
          <ShareButton />
          <Button variant="main" isDisabled={!bothChosen} onPress={() => playNow(page.state)}>
            {`Play ${count(loaded.sim.sims)} games`}
          </Button>
        </div>
      </PageHead>
      {sharedLine === null ? null : <p className={styles.quiet}>{sharedLine}</p>}
      <DroppedNote
        items={[...link.dropped, ...start.dropped].map((d) => ({
          text: d.text,
          playerName: d.playerId === null ? undefined : nameOf(d.playerId),
        }))}
      />
      <Columns>
        <div ref={boardsRef} data-boards="" data-pinned={pinnable ? "yes" : "no"} className={pinnable ? styles.pinned : undefined}>
          <MagnetTable zones={zones} players={players} board={board} label="Simulator boards" canMove={simRule}>
            <div className={styles.courts}>
              {sides.map(({ side, name, zones: [floor, bench] }) => (
                <section key={side} className={styles.side} aria-label={`${name}, ${side}`}>
                  <div className={styles.head}>
                    <h2 className={styles.name}>{name}</h2>
                    <p className={styles.sideWord}>{side}</p>
                    <div className={styles.change}>
                      <Button onPress={() => setPicking(side)}>Change team</Button>
                    </div>
                  </div>
                  <Court zone={floor} />
                  <Tray zone={bench} emptyText="Nobody on the bench" />
                </section>
              ))}
            </div>
          </MagnetTable>
          <p className={`${styles.quiet} ${styles.opening}`}>{courtsSentence(loaded.teams.season)}</p>
          {/* Always mounted, so a screen reader hears the sentence when it appears; empty it takes no room. */}
          <p role="status" className={styles.note}>{note}</p>
          {picking === null ? null : (
            <TeamPicker
              heading={`Choose the ${picking} team`}
              isOpen
              onOpenChange={(open) => {
                if (!open) setPicking(null);
              }}
              teams={loaded.teams.teams.map((t) => ({
                id: t.id,
                city: t.city,
                name: t.name,
                abbr: t.abbr,
                ...(t.id === page.state[picking === "home" ? "away" : "home"].team
                  ? { disabledReason: OTHER_SIDE_TEXT }
                  : {}),
              }))}
              current={page.state[picking].team ?? undefined}
              onPick={(id) => changeTeam(picking, id)}
            />
          )}
        </div>
        <div ref={resultRef}>
          <Panel label="Simulated games" busy={answer.status === "working"}>
            {stale ? (
              <div className={styles.staleRow}>
                <p className={styles.staleText}>{STALE_TEXT}</p>
                <Button onPress={() => playNow(page.state, true)}>Play again</Button>
              </div>
            ) : null}
            <Answer
              state={answer}
              nameOf={nameOf}
              sideName={(side) => (side === "home" ? shownHome : shownAway)}
              idle={IDLE_TEXT}
              minHeight={ANSWER_MIN_HEIGHT}
              canKeep={(k) => k.startsWith(`${subject}|`)}
            >
              {(value) => (
                <Result
                  answer={value}
                  homeName={shownHome}
                  awayName={shownAway}
                  nameOf={nameOf}
                  stale={stale}
                  testSentence={simulatorTestSentence(loaded.meta.tests)}
                  onNewGames={newGames}
                />
              )}
            </Answer>
          </Panel>
        </div>
      </Columns>
      {answer.status === "ready" ? <TestNote tiers={answer.value.tiers} ratingFrom={loaded.meta.ratings.trainSeasons[0]} /> : null}
    </div>
  );
}

/** The sticky top of the boards, the same as the gap above them in the CSS. */
const BOARDS_TOP = 16;

/**
 * Whether the boards may stick beside a long result: measured, so a column taller than the window
 * is never pinned and its foot stays reachable. Measured again when the window or the column changes.
 */
function usePinnable(ref: RefObject<HTMLDivElement | null>): boolean {
  const [pinnable, setPinnable] = useState(false);
  useEffect(() => {
    const column = ref.current;
    if (column === null) return undefined;
    const check = () => setPinnable(fitsWindow(column.offsetHeight, window.innerHeight, BOARDS_TOP));
    check();
    const observer = new ResizeObserver(check);
    observer.observe(column);
    window.addEventListener("resize", check);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", check);
    };
  }, [ref]);
  return pinnable;
}

interface ToolProps {
  readonly loaded: Loaded;
  readonly source: PageSource;
}

/** Reads the address, then shows the boards; a change from outside (Back, Forward) remounts them. */
function SimulatorTool({ loaded, source }: ToolProps) {
  const known = useMemo<KnownIds>(
    () => ({
      players: new Set(loaded.players.players.map((p) => p.id)),
      eraPlayers: new Set<number>(),
      teams: new Set(loaded.teams.teams.map((t) => t.id)),
      seasons: new Set(loaded.field.seasons.map((p) => p.season)),
    }),
    [loaded],
  );
  const link = useLinkState(decodeSim, encodeSim, known);
  return <SimulatorBoard key={link.epoch} loaded={loaded} source={source} link={link} />;
}

export interface SimulatorPageProps {
  readonly source: PageSource;
}

/** The simulator: two teams, their boards, and the games they play. The source supplies the files and the answers. */
export function SimulatorPage({ source }: SimulatorPageProps) {
  const load = useMemo(
    () =>
      async (): Promise<Loaded> => {
        const [teams, players, field, sim, meta] = await Promise.all([
          source.data.loadTeams(),
          source.data.loadPlayers(),
          source.data.loadField(),
          source.data.loadSim(),
          source.data.loadMeta(),
        ]);
        return { teams, players, field, sim, meta };
      },
    [source],
  );
  return (
    <WithData load={load} loadKey="simulator" minHeight={480}>
      {(loaded) => <SimulatorTool loaded={loaded} source={source} />}
    </WithData>
  );
}
