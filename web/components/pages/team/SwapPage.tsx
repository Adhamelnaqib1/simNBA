"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import type { BoardPlayer } from "@/components/board/types";
import { BeforeAfter } from "@/components/charts/BeforeAfter";
import { niceDomain } from "@/components/charts/scale";
import {
  Answer,
  Columns,
  PageHead,
  Panel,
  ShareButton,
  WithData,
} from "@/components/pages/frame";
import { SwapCourt, positionLetters } from "@/components/pages/team/SwapCourt";
import { changeWords, courtFive, minutesSentence, unratedSentence } from "@/components/pages/team/swapState";
import {
  type FileIndex,
  type TeamFiles,
  boardPlayers,
  indexFiles,
  knownIds,
  nameOf,
  openingTeam,
  pickerPlayers,
  positionOf,
  rosterOf,
  teamOptions,
} from "@/components/pages/team/teamFiles";
import { loadTeamFiles } from "@/components/pages/team/TeamPage";
import { BigFigure } from "@/components/ui/BigFigure";
import { Button } from "@/components/ui/Button";
import { DroppedNote, type DroppedItem } from "@/components/ui/DroppedNote";
import { plain, signed } from "@/components/ui/format";
import { LoadState } from "@/components/ui/LoadState";
import { PlayerPicker } from "@/components/ui/PlayerPicker";
import { TeamPicker } from "@/components/ui/TeamPicker";
import { TestNote } from "@/components/ui/TestNote";
import { replaceSlots } from "@/lib/state/minutes";
import type { PageSource } from "@/lib/results/source";
import type { ChangeAnswer } from "@/lib/results/types";
import { useAnswer } from "@/lib/results/useAnswer";
import { type SwapState, decodeSwap, encodeSwap, encodeTeam } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";
import type { Slot } from "@/lib/data/types";

import styles from "./SwapPage.module.css";
import teamStyles from "./TeamPage.module.css";

/** Everything the swap page holds: the team, its roster, who goes out, who comes in, and what was said last. */
export interface SwapView {
  readonly team: number;
  readonly slots: readonly Slot[];
  readonly out: number | null;
  readonly incoming: number | null;
  readonly message: string;
}

export interface SwapPageProps {
  readonly source: PageSource;
}

/** The player swap: one player goes out, one comes in, and the change in net rating is shown. */
export function SwapPage({ source }: SwapPageProps) {
  return (
    <WithData load={() => loadTeamFiles(source)} loadKey="swap-files" minHeight={640}>
      {(files) => <SwapLink files={files} source={source} />}
    </WithData>
  );
}

/** Reads the address once the files are in, and lists what it left out. */
function SwapLink({ files, source }: { readonly files: TeamFiles; readonly source: PageSource }) {
  const known = useMemo(() => knownIds(files), [files]);
  const index = useMemo(() => indexFiles(files), [files]);
  const link = useLinkState(decodeSwap, encodeSwap, known);
  const opening = useMemo(() => swapOpening(files, link.initial), [files, link.initial]);
  const dropped: DroppedItem[] = link.dropped.map((d) => ({
    text: d.text,
    playerName: d.playerId === null ? undefined : nameOf(index, d.playerId),
  }));
  if (opening === undefined) {
    return <LoadState state="empty" title="No team to show" text="The data has no teams to swap in." plain />;
  }
  return (
    <SwapBody key={link.epoch} files={files} source={source} opening={opening} dropped={dropped} write={link.write} />
  );
}

/** The view a page opens with: the link's team and roster, or the default team's real roster, with nothing chosen. */
function swapOpening(files: TeamFiles, start: SwapState): SwapView | undefined {
  const team = openingTeam(files, start.team);
  if (team === undefined) return undefined;
  const slots = start.slots.length > 0 ? start.slots : rosterOf(team);
  return { team: team.id, slots, out: start.out, incoming: start.in, message: "" };
}

function toSwapState(view: SwapView): SwapState {
  return { team: view.team, slots: [...view.slots], out: view.out, in: view.incoming };
}

interface BodyProps {
  readonly files: TeamFiles;
  readonly source: PageSource;
  readonly opening: SwapView;
  readonly dropped: readonly DroppedItem[];
  readonly write: (state: SwapState) => void;
}

function SwapBody({ files, source, opening, dropped, write }: BodyProps) {
  const index: FileIndex = useMemo(() => indexFiles(files), [files]);
  const players = useMemo(() => boardPlayers(files.players.players), [files]);
  const playerMap = useMemo(() => new Map(players.map((p) => [p.id, p] as const)), [players]);
  const [view, setView] = useState<SwapView>(opening);
  const edited = useRef(false);
  const [picking, setPicking] = useState(false);
  const [choosingTeam, setChoosingTeam] = useState(false);
  const team = index.teamById.get(view.team);

  function update(next: SwapView): void {
    edited.current = true;
    setView(next);
  }

  useEffect(() => {
    if (edited.current) write(toSwapState(view));
  }, [view, write]);

  const onTeam = new Set(view.slots.map((s) => s.playerId));
  const ready = view.out !== null && view.incoming !== null;
  const swapState = toSwapState(view);
  const answer = useAnswer(
    ready ? (signal) => source.engine.swap(swapState, signal) : null,
    `${view.team}|${encodeSwap(swapState)}`,
  );
  const value = answer.status === "ready" ? answer.value : answer.status === "working" ? answer.previous?.value ?? null : null;
  const court = courtFive(view.slots, view.out, (id) => positionOf(index, id));
  const outgoing = view.out === null ? null : playerMap.get(view.out) ?? null;
  const incomingPlayer = view.incoming === null ? null : playerMap.get(view.incoming) ?? null;

  function keep(): void {
    if (view.out === null || view.incoming === null) return;
    const change = replaceSlots(view.slots, [view.out], [view.incoming]);
    const incomingName = nameOf(index, view.incoming);
    update({
      team: view.team,
      slots: change.slots,
      out: null,
      incoming: null,
      message: `${incomingName} is on the team now.`,
    });
  }

  function changeTeam(teamId: number): void {
    const next = index.teamById.get(teamId);
    if (next === undefined) return;
    update({
      team: next.id,
      slots: rosterOf(next),
      out: null,
      incoming: null,
      message: `${next.city} ${next.name} are on the board now.`,
    });
  }

  const title = team === undefined ? "Swap a player" : `Swap a player on ${team.city}`;

  return (
    <>
      <PageHead title={title}>
        <Button onPress={() => setChoosingTeam(true)}>Change team</Button>
        <ShareButton />
        <Button variant="main" onPress={ready ? keep : () => setPicking(true)} isDisabled={ready && answer.status !== "ready"}>
          {ready ? "Keep this swap" : "Choose who comes in"}
        </Button>
      </PageHead>
      <DroppedNote items={dropped} />
      <Columns>
        <div className={styles.side}>
          <SwapCourt
            floor={court.floor}
            ringAt={view.out === null ? null : court.floor.indexOf(null)}
            players={playerMap}
            onChoose={(id) => update({ ...view, out: id, incoming: view.incoming === id ? null : view.incoming })}
            onRing={() => setPicking(true)}
          />
          <div className={styles.magnets}>
            <div className={styles.magnetBox}>
              <p className={styles.boxLabel}>Going out</p>
              {outgoing === null ? (
                <p className={styles.boxEmpty}>Nobody yet.</p>
              ) : (
                <PlayerLine player={outgoing} minutes={view.slots.find((s) => s.playerId === outgoing.id)?.minutes ?? 0} />
              )}
            </div>
            <div className={styles.magnetBox}>
              <p className={styles.boxLabel}>Coming in</p>
              {incomingPlayer === null ? (
                <>
                  <p className={styles.boxEmpty}>Nobody yet.</p>
                  <Button onPress={() => setPicking(true)}>Pick from all players</Button>
                </>
              ) : (
                <>
                  <PlayerLine player={incomingPlayer} minutes={minutesOf(view.slots, view.out)} />
                  <Button onPress={() => setPicking(true)}>Choose someone else</Button>
                </>
              )}
            </div>
          </div>
          {outgoing !== null && incomingPlayer !== null ? (
            <p className={teamStyles.note}>
              {minutesSentence(incomingPlayer.name, outgoing.name, (minutesOf(view.slots, view.out) ?? 0))}
            </p>
          ) : null}
          <BenchList
            bench={court.bench}
            index={index}
            players={playerMap}
            onChoose={(id) => update({ ...view, out: id, incoming: view.incoming === id ? null : view.incoming })}
          />
        </div>
        <Panel label="Change in net rating" busy={answer.status === "working"}>
          <Answer
            state={answer}
            nameOf={(id) => nameOf(index, id)}
            idle={<p>{view.out === null ? "Tap the player who goes out." : "Choose who comes in."}</p>}
            minHeight={420}
            canKeep={(key) => key.startsWith(`${view.team}|`)}
          >
            {(change) => (
              <ChangeFigures
                change={change}
                outId={view.out}
                inId={view.incoming}
                index={index}
              />
            )}
          </Answer>
          {view.message === "" ? null : (
            <p className={teamStyles.note}>
              {view.message} Swap someone else or{" "}
              <Link href={`/?${encodeTeam({ team: view.team, slots: [...view.slots], floor: [] })}`}>
                open the team in Team builder
              </Link>
              .
            </p>
          )}
        </Panel>
      </Columns>
      {value === null ? null : <TestNote tiers={value.tiers} />}
      <PlayerPicker
        heading="Choose who comes in"
        players={pickerPlayers(files.players.players, onTeam)}
        isOpen={picking}
        onOpenChange={setPicking}
        onPick={(id) => update({ ...view, incoming: id })}
      />
      <TeamPicker
        heading="Choose a team"
        teams={teamOptions(files.teams.teams)}
        current={view.team}
        isOpen={choosingTeam}
        onOpenChange={setChoosingTeam}
        onPick={changeTeam}
      />
    </>
  );
}

/** The minutes a player has on the roster, or null when he is not on it. */
function minutesOf(slots: readonly Slot[], playerId: number | null): number | null {
  return slots.find((s) => s.playerId === playerId)?.minutes ?? null;
}

/** A player's name, position and minutes on one line, with the position in words when it is not known. */
function PlayerLine({ player, minutes }: { readonly player: BoardPlayer; readonly minutes: number | null }) {
  return (
    <p className={styles.line}>
      <span className={styles.lineName}>{player.name}</span>
      <span className={styles.linePos}>{positionLetters(player.pos)}</span>
      {minutes === null ? null : <span className={styles.lineMinutes}>{plain(minutes, 1)} minutes</span>}
    </p>
  );
}

/** The bench in roster order. Choosing a player puts him as the one going out. */
function BenchList({
  bench,
  index,
  players,
  onChoose,
}: {
  readonly bench: readonly number[];
  readonly index: FileIndex;
  readonly players: ReadonlyMap<number, BoardPlayer>;
  readonly onChoose: (playerId: number) => void;
}) {
  if (bench.length === 0) return null;
  return (
    <ul className={styles.bench} aria-label="Bench">
      {bench.map((id) => {
        const player = players.get(id);
        if (player === undefined) return null;
        return (
          <li key={id}>
            <Button onPress={() => onChoose(id)}>
              {nameOf(index, id)}
              <span className={styles.benchPos}>{positionLetters(positionOf(index, id))}</span>
            </Button>
          </li>
        );
      })}
    </ul>
  );
}

/** The change: the hero figure with its words, before and after on one axis each, and who has no rating. */
function ChangeFigures({
  change,
  outId,
  inId,
  index,
}: {
  readonly change: ChangeAnswer;
  readonly outId: number | null;
  readonly inId: number | null;
  readonly index: FileIndex;
}) {
  const unrated = unratedSentence(
    change.unrated.filter((id) => id === outId || id === inId).map((id) => nameOf(index, id)),
  );
  const net = [change.before.net, change.after.net];
  const domainNet = niceDomain(net.flatMap((e) => [e.lo, e.hi]));
  const domainOff = niceDomain([change.before.ortg, change.after.ortg].flatMap((e) => [e.lo, e.hi]));
  const domainDef = niceDomain([change.before.drtg, change.after.drtg].flatMap((e) => [e.lo, e.hi]));
  return (
    <div className={teamStyles.figures}>
      <BigFigure
        size="hero"
        label="Change in net rating, points per 100 possessions"
        estimate={change.change.net}
        format={(x) => signed(x, 1)}
      />
      <p className={teamStyles.lead}>{changeWords(change.change.net)}</p>
      {unrated === null ? null : <p className={teamStyles.note}>{unrated}</p>}
      <BeforeAfter label="Net rating" before={change.before.net} after={change.after.net} domain={domainNet} format={(x) => signed(x, 1)} />
      <BeforeAfter label="Offence, points scored" before={change.before.ortg} after={change.after.ortg} domain={domainOff} format={(x) => plain(x, 1)} />
      <BeforeAfter label="Defence, points allowed" before={change.before.drtg} after={change.after.drtg} domain={domainDef} format={(x) => plain(x, 1)} />
    </div>
  );
}
