"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { type BoardPlayer, Court, MagnetTable, Tray, applyMove, useBoard } from "@/components/board";
import type { Move, Placement, Zone } from "@/components/board";
import { BeforeAfter } from "@/components/charts/BeforeAfter";
import { Answer, Panel, PageHead, ShareButton, WithData } from "@/components/pages/frame";
import { samePlacement } from "@/components/pages/games/placement";
import {
  changeSentence,
  courtsSentence,
  pageNames,
  sharedSentence,
  type TeamPlace,
  unratedSentence,
  zeroMinutesSentence,
} from "@/components/pages/games/words";
import { firstVisitTeams, type FirstVisit } from "@/components/pages/games/firstVisit";
import { type TradeSide, tradeRule, tradeZones } from "@/components/pages/games/tradeBoard";
import { openingTrade, opensOnDefaults } from "@/components/pages/games/tradeOpening";
import {
  type TradeHistory,
  type TradeLoaded,
  canUndo,
  chooseTeam,
  clearTrade,
  commitLayout,
  moveMinute,
  resetMinutes,
  rostersOf,
  settleMinutes,
  startTrade,
  undoTrade,
} from "@/components/pages/games/tradeState";
import { Button } from "@/components/ui/Button";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { MinutesSlider } from "@/components/ui/MinutesSlider";
import { PlayerPicker, type PickerPlayer } from "@/components/ui/PlayerPicker";
import { TeamPicker } from "@/components/ui/TeamPicker";
import { TestNote } from "@/components/ui/TestNote";
import { cityName } from "@/components/ui/teamCity";
import { BigFigure } from "@/components/ui/BigFigure";
import { plain, signed } from "@/components/ui/format";
import { playerDetail, sharedNames } from "@/components/ui/playerDetail";
import type { FieldFile, Meta, PlayersFile, TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { Estimate, TradeAnswer } from "@/lib/results/types";
import { useAnswer } from "@/lib/results/useAnswer";
import { decodeTrade, encodeTrade, type KnownIds, type TradeState } from "@/lib/state/url";
import { type TradeRosters, minutesAfterTrade } from "@/lib/state/tradeMinutes";
import { type LinkState, useLinkState } from "@/lib/state/useLinkState";

import { measureDomains, type MeasureDomains } from "./measureScale";

import styles from "./TradePage.module.css";

const IDLE_TEXT = "Choose two teams, then tap a player.";
const SEND_TEXT = "Tap a player to send them to the other team.";
const NO_TEAMS_TEXT = "Choose both teams first.";
const NOTE_TEXT = "Salaries and trade rules are not checked.";
const OTHER_SIDE_TEXT = "already on the other side";
const SYSTEM_FIT_TEXT = "System fit is not counted, because it did not improve the predictions.";
const LANE: Record<TradeSide, string> = { a: "to-b", b: "to-a" };

/** One team's place on the boards: its side, its name and its court and bench zones. */
interface TeamSlot {
  readonly side: TradeSide;
  readonly name: string;
  readonly floor: Zone;
  readonly bench: Zone;
}

interface Loaded extends TradeLoaded {
  readonly teams: TeamsFile;
  readonly players: PlayersFile;
  readonly meta: Meta;
  readonly field: FieldFile;
}

function boardPlayers(players: PlayersFile): BoardPlayer[] {
  return players.players.map((p) => ({ id: p.id, name: p.name, pos: p.pos, rated: p.draw !== null }));
}

/** Where a player stands on the boards, or null when the player is nowhere on them. */
function locate(placement: Placement, playerId: number): string | null {
  for (const [zone, list] of Object.entries(placement)) {
    if (list.includes(playerId)) return zone;
  }
  return null;
}

/** "2 to Boston, 1 to Oklahoma City": the lane in words, for the summary a phone keeps in view. */
function laneSummary(trade: TradeState, aName: string, bName: string): string {
  const toB = trade.aOut.length;
  const toA = trade.bOut.length;
  const parts: string[] = [];
  if (toB > 0) parts.push(`${toB} to ${bName}`);
  if (toA > 0) parts.push(`${toA} to ${aName}`);
  return parts.join(", ");
}

/** One scale per measure, shared by both teams: net rating, and offence and defence together. */
function resultScales(answer: TradeAnswer): MeasureDomains {
  const ratings = [answer.a.before, answer.a.after, answer.b.before, answer.b.after];
  const values = (pick: (r: (typeof ratings)[number]) => Estimate[]): number[] =>
    ratings.flatMap(pick).flatMap((e) => [e.point, e.lo, e.hi]);
  return measureDomains({
    net: values((r) => [r.net]),
    rating: values((r) => [r.ortg, r.drtg]),
  });
}

interface TeamResultProps {
  readonly name: string;
  readonly side: TradeSide;
  readonly answer: TradeAnswer["a"];
  readonly scales: MeasureDomains;
  readonly nameOf: (id: number) => string;
  /** Players who came in with the trade and get 0 minutes on this team. */
  readonly atZero: readonly string[];
}

/** The incoming players of one team who play 0 minutes after the trade, named in the order of the team. */
function incomingAtZero(rosters: TradeRosters, trade: TradeState, side: TradeSide, nameOf: (id: number) => string): string[] {
  const incoming = new Set(side === "a" ? trade.bOut : trade.aOut);
  return minutesAfterTrade(rosters, trade, side)
    .filter((slot) => incoming.has(slot.playerId) && slot.minutes === 0)
    .map((slot) => nameOf(slot.playerId));
}

/** One team after the trade: its net change in words, and its ratings before and after on the shared scale. */
function TeamResult({ name, side, answer, scales, nameOf, atZero }: TeamResultProps) {
  const tone = side === "a" ? "accent" : "other";
  const unrated = unratedSentence(answer.unrated.map(nameOf));
  const zero = zeroMinutesSentence(atZero);
  const format = (x: number) => plain(x, 1);
  const signedText = (x: number) => signed(x, 1);
  return (
    <>
      <h2 className={styles.teamName}>{`${name} after the trade`}</h2>
      <div className={styles.verdict}>
        <BigFigure
          label="Change in net rating"
          estimate={answer.change.net}
          format={signedText}
          size="side"
          rangeWords={() => changeSentence(answer.change.net)}
        />
      </div>
      <BeforeAfter label="Net rating" before={answer.before.net} after={answer.after.net} domain={scales.net} format={signedText} reference={0} tone={tone} />
      <BeforeAfter label="Offence, points scored" before={answer.before.ortg} after={answer.after.ortg} domain={scales.rating} format={format} tone={tone} />
      <BeforeAfter label="Defence, points allowed (fewer is better)" before={answer.before.drtg} after={answer.after.drtg} domain={scales.rating} format={format} tone={tone} />
      {zero === null ? null : <p className={styles.quiet}>{zero}</p>}
      {unrated === null ? null : <p className={styles.quiet}>{unrated}</p>}
    </>
  );
}

interface BoardProps {
  readonly loaded: Loaded;
  readonly source: PageSource;
  readonly link: LinkState<TradeState>;
  /** The first-visit teams the lab opens with when the address names no team. */
  readonly defaults: FirstVisit | null;
}

/** The query of the address now; there is none on the server. */
function currentSearch(): string {
  return typeof window === "undefined" ? "" : window.location.search;
}

/** The trade nobody has made: the address stays bare for it. */
const EMPTY_TRADE: TradeState = { a: null, b: null, aOut: [], bOut: [], minutes: [] };

/** The lab once its files are loaded. Remounted when the address changes from outside. */
function TradeBoard({ loaded, source, link, defaults }: BoardProps) {
  const [start] = useState(() => startTrade(link.initial, loaded));
  // Read once per mount: the board remounts when the address changes from outside, as the link does.
  const [onDefaults] = useState(() => opensOnDefaults(currentSearch(), defaults));
  const [history, setHistory] = useState<TradeHistory>(start.history);
  const { trade, layout } = history.now;
  const rosters = rostersOf(loaded, trade);
  const [picking, setPicking] = useState<TradeSide | null>(null);
  const [sending, setSending] = useState<TradeSide | null>(null);
  const [minutesOpen, setMinutesOpen] = useState<TradeSide | null>(null);
  // Whether a press on a slider is going on: a drag ends when it is let go, while a run of arrow
  // keys, and input with no press at all, end when the reader leaves the slider.
  const pressed = useRef(false);

  const cityOf = (id: number | null): string => {
    const team = loaded.teams.teams.find((t) => t.id === id);
    return team === undefined ? "" : cityName(team);
  };
  const placeOf = (id: number | null): TeamPlace | null => loaded.teams.teams.find((t) => t.id === id) ?? null;
  const [aLabel, bLabel] = pageNames(placeOf(trade.a), placeOf(trade.b));
  const aName = aLabel || "First team";
  const bName = bLabel || "Second team";
  const bothChosen = trade.a !== null && trade.b !== null;
  const nameMap = useMemo(() => new Map(loaded.players.players.map((p) => [p.id, p.name] as const)), [loaded]);
  const nameOf = (id: number): string => nameMap.get(id) ?? `Player ${id}`;
  const zones = useMemo(() => tradeZones(aName, bName), [aName, bName]);
  const players = useMemo(() => boardPlayers(loaded.players), [loaded]);
  const board = useBoard(zones, layout, players);
  const [aZone, aBench, toB, toA, bZone, bBench] = zones;

  // The address follows the trade; the link writes it after a short quiet time.
  const { write } = link;
  const shown = onDefaults && history.past.length === 0 ? EMPTY_TRADE : trade;
  useEffect(() => {
    write(shown);
  }, [write, shown]);

  // A move on the boards is the page's change: the lane says who left. Changed during the draw, as on
  // the simulator, so the board and the page never disagree on screen.
  if (!samePlacement(board.placement, layout)) {
    setHistory(commitLayout(history, board.placement, loaded));
  }

  // Nobody is in the lane yet, so there is no trade to answer: the page waits and says what to do.
  const inLane = trade.aOut.length + trade.bOut.length > 0;
  const asking = bothChosen && inLane;
  // A question is about one pair of teams: the answer to an earlier trade of the same pair may stay, dimmed.
  const subject = `${trade.a}-${trade.b}`;
  const key = asking ? `${subject}|${encodeTrade(trade)}` : "";
  const ask = asking ? (signal: AbortSignal) => source.engine.trade(trade, signal) : null;
  const answer = useAnswer(ask, key);
  const result = answer.status === "ready" ? answer.value : null;

  // Undo removes its own button when nothing is left to undo, so the focus is moved to Clear trade.
  // Clear trade is never disabled, so the page heading (not focusable in the frame) is never the target.
  const pageRef = useRef<HTMLDivElement>(null);
  const undoing = useRef(false);
  useEffect(() => {
    if (!undoing.current) return;
    undoing.current = false;
    if (canUndo(history)) return;
    const clear = Array.from(pageRef.current?.querySelectorAll("button") ?? []).find((b) => b.textContent === "Clear trade");
    clear?.focus();
  }, [history]);

  function undo(): void {
    undoing.current = true;
    apply(undoTrade(history), "The last change is undone.");
  }

  function apply(next: TradeHistory, message: string): void {
    setHistory(next);
    board.replace(next.now.layout, message);
  }

  function changeTeam(side: TradeSide, teamId: number): void {
    // Picking the team already chosen changes nothing, so it is not a step to undo.
    if ((side === "a" ? trade.a : trade.b) === teamId) return;
    apply(chooseTeam(history, side, teamId, loaded), `The ${side === "a" ? "first" : "second"} team is now ${cityOf(teamId)}.`);
  }

  function sendPlayer(side: TradeSide, playerId: number): void {
    const from = locate(layout, playerId);
    if (from === null) return;
    const lane = LANE[side];
    const move: Move = {
      playerId,
      from: { zone: from, index: Math.max(0, (layout[from] ?? []).indexOf(playerId)) },
      to: { zone: lane, index: (layout[lane] ?? []).length },
    };
    if (tradeRule(move, null) !== null) return;
    const placed = applyMove(zones, layout, move);
    if (!placed.ok) return;
    apply(commitLayout(history, placed.placement, loaded), `${nameOf(playerId)} is in the lane.`);
  }

  const teamPlayers = (side: TradeSide): PickerPlayer[] => {
    const home = side === "a" ? aZone : bZone;
    const bench = side === "a" ? aBench : bBench;
    const atHome = [...(layout[home.id] ?? []), ...(layout[bench.id] ?? [])];
    const roster = side === "a" ? rosters.a : rosters.b;
    const shared = sharedNames(loaded.players.players);
    return (roster ?? [])
      .filter((s) => atHome.includes(s.playerId))
      .map((s) => {
        const player = loaded.players.players.find((p) => p.id === s.playerId);
        return {
          id: s.playerId,
          name: nameOf(s.playerId),
          detail: player === undefined ? "no position" : playerDetail(player, shared.has(player.name)),
        };
      });
  };

  /** The sliders for one team after the trade: the reset sits first, quiet, and the list follows. */
  const minutesBlock = (side: TradeSide, name: string) => (
    <section className={styles.minutes} aria-labelledby={`minutes-${side}`}>
      <div className={styles.minutesHead}>
        <h3 id={`minutes-${side}`} className={styles.minutesTitle}>{`Minutes for ${name} after the trade`}</h3>
        <Button onPress={() => apply(resetMinutes(history), "Minutes are back to the start.")}>Reset minutes</Button>
      </div>
      <div className={styles.minutesList}>
        {minutesAfterTrade(rosters, trade, side).map((slot) => (
          <div
            key={slot.playerId}
            // Capture, so a run of keys on any slider is one step before this press moves a value.
            onPointerDownCapture={() => {
              pressed.current = true;
              setHistory(settleMinutes);
            }}
            onKeyDownCapture={() => {
              pressed.current = false;
            }}
            onBlur={(event) => {
              // A press can take the focus off a slider for a moment; its drag is not over then.
              if (!pressed.current && !event.currentTarget.contains(event.relatedTarget)) setHistory(settleMinutes);
            }}
          >
            <MinutesSlider
              playerName={nameOf(slot.playerId)}
              minutes={slot.minutes}
              onChange={(value) => setHistory((h) => moveMinute(h, slot.playerId, value, loaded))}
              onChangeEnd={() => {
                // Each arrow press ends with this too, but a run of presses is one step.
                if (!pressed.current) return;
                pressed.current = false;
                setHistory(settleMinutes);
              }}
            />
          </div>
        ))}
      </div>
    </section>
  );

  const sharedLine = sharedSentence(rosters.shared, loaded.teams.season, nameOf, (id) => (id === trade.a ? aName : bName));
  const teamA: TeamSlot = { side: "a", name: aName, floor: aZone, bench: aBench };
  const teamB: TeamSlot = { side: "b", name: bName, floor: bZone, bench: bBench };
  const heading = bothChosen ? `${aName} and ${bName} trade` : "Trade lab";
  // The first thing to do, until a player is in the lane; then the lane's summary. Both share one line.
  const statusText = inLane ? laneSummary(trade, aName, bName) : bothChosen ? "" : IDLE_TEXT;
  /** One team's court, bench and buttons. The lane sits between the two teams in the DOM too. */
  const teamSection = ({ side, name, floor, bench }: TeamSlot) => (
    <section key={side} className={`${styles.team} ${side === "b" ? styles.second : styles.first}`} aria-label={`${name} players`}>
      <div className={styles.head}>
        <h2 className={styles.name}>{name}</h2>
        <div className={styles.change}>
          <Button onPress={() => setPicking(side)}>{(side === "a" ? trade.a : trade.b) === null ? "Choose team" : "Change team"}</Button>
        </div>
      </div>
      <Court zone={floor} />
      <Tray zone={bench} emptyText="Nobody on the bench" />
      <div className={styles.quietRow}>
        <Button isDisabled={!bothChosen} onPress={() => setSending(side)}>
          Send a player
        </Button>
        <Button
          isDisabled={(side === "a" ? trade.a : trade.b) === null}
          aria-expanded={minutesOpen === side}
          onPress={() => setMinutesOpen(minutesOpen === side ? null : side)}
        >
          Change minutes
        </Button>
        {bothChosen ? null : <p className={`${styles.quiet} ${styles.reason}`}>{NO_TEAMS_TEXT}</p>}
      </div>
      {minutesOpen === side && (side === "a" ? trade.a : trade.b) !== null ? minutesBlock(side, name) : null}
    </section>
  );

  return (
    <div className={styles.page} ref={pageRef}>
      <PageHead title={heading} note={NOTE_TEXT}>
        <div className={styles.actions}>
          <ShareButton />
          <Button onPress={undo} isDisabled={!canUndo(history)}>
            Undo
          </Button>
          <Button onPress={() => apply(clearTrade(history, loaded), "The trade is cleared.")}>Clear trade</Button>
        </div>
      </PageHead>
      {sharedLine === null ? null : <p className={styles.quiet}>{sharedLine}</p>}
      <DroppedNote
        items={[...link.dropped, ...start.dropped].map((d) => ({ text: d.text, playerName: d.playerId === null ? undefined : nameOf(d.playerId) }))}
      />
      <MagnetTable zones={zones} players={players} board={board} label="Trade lab boards" canMove={tradeRule}>
        <div className={styles.boards}>
          {/* First in the boards, so a phone keeps it in view above both teams. */}
          <p className={styles.status} data-lane={inLane ? "yes" : "no"}>
            {statusText}
          </p>
          {teamSection(teamA)}
          <div className={styles.lane}>
            {/* Hidden, not removed, until both teams are chosen: the zones stay on the board. */}
            <div hidden={!bothChosen}>
              <Tray zone={toB} emptyText={`Tap or drag a ${aName} player here.`} showLabel />
            </div>
            <div hidden={!bothChosen}>
              <Tray zone={toA} emptyText={`Tap or drag a ${bName} player here.`} showLabel />
            </div>
          </div>
          {teamSection(teamB)}
        </div>
      </MagnetTable>
      <p className={styles.quiet}>{courtsSentence(loaded.teams.season)}</p>
      {picking === null ? null : (
        <TeamPicker
          heading={`Choose the ${picking === "a" ? "first" : "second"} team`}
          isOpen
          onOpenChange={(open) => {
            if (!open) setPicking(null);
          }}
          teams={loaded.teams.teams.map((t) => ({
            id: t.id,
            city: t.city,
            name: t.name,
            abbr: t.abbr,
            ...(t.id === (picking === "a" ? trade.b : trade.a) ? { disabledReason: OTHER_SIDE_TEXT } : {}),
          }))}
          current={(picking === "a" ? trade.a : trade.b) ?? undefined}
          onPick={(id) => changeTeam(picking, id)}
        />
      )}
      {sending === null ? null : (
        <PlayerPicker
          heading={`Send a player from ${sending === "a" ? aName : bName}`}
          players={teamPlayers(sending)}
          isOpen
          onOpenChange={(open) => {
            if (!open) setSending(null);
          }}
          onPick={(id) => sendPlayer(sending, id)}
        />
      )}
      <Answer
        state={answer}
        nameOf={nameOf}
        idle={bothChosen ? <p>{SEND_TEXT}</p> : null}
        // Room for the answer while it is worked out, so the page does not jump; not kept after a failure.
        minHeight={asking && answer.status === "working" ? 240 : 0}
        sideName={(side) => (side === "a" ? aName : bName)}
        canKeep={(k) => k.startsWith(`${subject}|`)}
      >
        {(value) => (
          <ResultPanels
            answer={value}
            aName={aName}
            bName={bName}
            nameOf={nameOf}
            atZero={answer.status === "ready" ? { a: incomingAtZero(rosters, trade, "a", nameOf), b: incomingAtZero(rosters, trade, "b", nameOf) } : EMPTY_ZERO}
          />
        )}
      </Answer>
      <p className={styles.quiet}>
        {SYSTEM_FIT_TEXT} <Link className={styles.link} href="/fit/">See System fit</Link>
      </p>
      {result === null ? null : <TestNote tiers={result.a.tiers} ratingFrom={loaded.meta.ratings.trainSeasons[0]} />}
    </div>
  );
}

interface ResultPanelsProps {
  readonly answer: TradeAnswer;
  readonly aName: string;
  readonly bName: string;
  readonly nameOf: (id: number) => string;
  readonly atZero: { readonly a: readonly string[]; readonly b: readonly string[] };
}

const EMPTY_ZERO = { a: [], b: [] };

/** The two teams' results, side by side, on one shared scale. */
function ResultPanels({ answer, aName, bName, nameOf, atZero }: ResultPanelsProps) {
  const scales = resultScales(answer);
  return (
    <div className={styles.results}>
      <Panel label={`${aName} after the trade`}>
        <TeamResult name={aName} side="a" answer={answer.a} scales={scales} nameOf={nameOf} atZero={atZero.a} />
      </Panel>
      <Panel label={`${bName} after the trade`}>
        <TeamResult name={bName} side="b" answer={answer.b} scales={scales} nameOf={nameOf} atZero={atZero.b} />
      </Panel>
    </div>
  );
}

interface ToolProps {
  readonly loaded: Loaded;
  readonly source: PageSource;
}

/** Reads the address, then shows the lab; a change from outside (Back, Forward) remounts it. */
function TradeTool({ loaded, source }: ToolProps) {
  const defaults = useMemo<FirstVisit | null>(() => firstVisitTeams(loaded.field, loaded.teams), [loaded]);
  const known = useMemo<KnownIds>(
    () => ({
      players: new Set(loaded.players.players.map((p) => p.id)),
      eraPlayers: new Set<number>(),
      teams: new Set(loaded.teams.teams.map((t) => t.id)),
      seasons: new Set<string>(),
    }),
    [loaded],
  );
  const decode = (text: string, keys: KnownIds) => openingTrade(decodeTrade(text, keys), text, defaults);
  const link = useLinkState(decode, encodeTrade, known);
  return <TradeBoard key={link.epoch} loaded={loaded} source={source} link={link} defaults={defaults} />;
}

export interface TradePageProps {
  readonly source: PageSource;
}

/** The trade lab: two teams, a lane between them, and what the trade does to each. */
export function TradePage({ source }: TradePageProps) {
  const load = useMemo(
    () =>
      async (): Promise<Loaded> => {
        const [teams, players, meta, field] = await Promise.all([
          source.data.loadTeams(),
          source.data.loadPlayers(),
          source.data.loadMeta(),
          source.data.loadField(),
        ]);
        return { teams, players, meta, field };
      },
    [source],
  );
  return (
    <WithData load={load} loadKey="trade" minHeight={480}>
      {(loaded) => <TradeTool loaded={loaded} source={source} />}
    </WithData>
  );
}
