"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { Button as AriaButton } from "react-aria-components";

import { ChoiceBoard, Court, Tray } from "@/components/board";
import type { BoardPlayer, Placement } from "@/components/board/types";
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
import { BENCH, FLOOR } from "@/components/pages/team/rosterState";
import { changeWords, checkSwapLink, courtFive, minutesSentence, unratedSentence } from "@/components/pages/team/swapState";
import {
  type FileIndex,
  type TeamFiles,
  boardPlayers,
  indexFiles,
  knownIds,
  loadTeamFiles,
  nameOf,
  openingTeam,
  pickerPlayers,
  positionOf,
  rosterOf,
  teamOptions,
} from "@/components/pages/team/teamFiles";
import { BigFigure } from "@/components/ui/BigFigure";
import srOnly from "@/components/ui/srOnly.module.css";
import { Button } from "@/components/ui/Button";
import { DroppedNote, type DroppedItem } from "@/components/ui/DroppedNote";
import { plain, signed } from "@/components/ui/format";
import { LoadState } from "@/components/ui/LoadState";
import { PlayerPicker } from "@/components/ui/PlayerPicker";
import { TeamPicker } from "@/components/ui/TeamPicker";
import { TestNote } from "@/components/ui/TestNote";
import { cityName } from "@/components/ui/teamCity";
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
  /** True only after "Keep this swap": the line that offers to swap again or open the team follows it. */
  readonly kept: boolean;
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
  const known = useMemo(() => knownIds(files, [files.teams.season]), [files]);
  const index = useMemo(() => indexFiles(files), [files]);
  const link = useLinkState(decodeSwap, encodeSwap, known);
  const opened = useMemo(() => swapOpening(files, index, link.initial), [files, index, link.initial]);
  if (opened === undefined) {
    return <LoadState state="empty" title="No team to show" text="The data has no teams to swap in." plain />;
  }
  const dropped: DroppedItem[] = [
    ...link.dropped.map((d) => ({ text: d.text, playerName: d.playerId === null ? undefined : nameOf(index, d.playerId) })),
    ...opened.dropped,
  ];
  return (
    <SwapBody key={link.epoch} files={files} source={source} opening={opened.view} dropped={dropped} write={link.write} />
  );
}

/**
 * The view a page opens with: the link's team and roster, or the default team's real roster, with
 * nothing chosen. A link part the team cannot use is left out, and the note says which one.
 */
function swapOpening(
  files: TeamFiles,
  index: FileIndex,
  start: SwapState,
): { readonly view: SwapView; readonly dropped: DroppedItem[] } | undefined {
  const team = openingTeam(files, start.team);
  if (team === undefined) return undefined;
  const slots = start.slots.length > 0 ? start.slots : rosterOf(team);
  const link = checkSwapLink(start.out, start.in, new Set(slots.map((s) => s.playerId)));
  const dropped: DroppedItem[] = [];
  if (start.out !== null && link.out === null) {
    dropped.push(droppedPart(index, `${nameOf(index, start.out)} is not on the ${cityName(team)} team, so that part of the link was left out.`, start.out));
  }
  if (start.in !== null && link.incoming === null) {
    dropped.push(droppedPart(index, `${nameOf(index, start.in)} is already on the ${cityName(team)} team, so that part of the link was left out.`, start.in));
  }
  return { view: { team: team.id, slots, out: link.out, incoming: link.incoming, message: "", kept: false }, dropped };
}

function droppedPart(index: FileIndex, text: string, playerId: number): DroppedItem {
  return { text, playerName: nameOf(index, playerId) };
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
  const [announcement, setAnnouncement] = useState("");
  const comingIn = useRef<HTMLButtonElement>(null);
  const statusLine = useRef<HTMLParagraphElement>(null);
  const focusResultAfterKeep = useRef(false);
  // The first result is spoken once, and only when the visitor's pick led to it: Answer does not
  // announce a first answer, and a shared link opens with its result already chosen.
  const pickedIncoming = useRef(false);
  const firstResultSeen = useRef(false);
  const problemSeen = useRef(false);
  const team = index.teamById.get(view.team);

  function update(next: SwapView): void {
    edited.current = true;
    setView(next);
  }

  useEffect(() => {
    if (edited.current) write(toSwapState(view));
  }, [view, write]);

  // After Keep the focus goes to the line that says so. Only Keep sets the flag, so opening a
  // link never moves the focus.
  useEffect(() => {
    if (!focusResultAfterKeep.current) return;
    focusResultAfterKeep.current = false;
    statusLine.current?.focus();
  });

  const onTeam = new Set(view.slots.map((s) => s.playerId));
  const ready = view.out !== null && view.incoming !== null;
  const swapState = toSwapState(view);
  const answer = useAnswer(
    ready ? (signal) => source.engine.swap(swapState, signal) : null,
    `${view.team}|${encodeSwap(swapState)}`,
  );
  const answerWorking = ready && answer.status !== "ready";
  useEffect(() => {
    if (answer.status === "problem" || answer.status === "failed") problemSeen.current = true;
    if (answer.status !== "ready" || firstResultSeen.current) return;
    firstResultSeen.current = true;
    // The shared answer says its own update once a problem or a failure came first, so this is
    // said only for a first result that follows the visitor's pick with no problem before it.
    if (pickedIncoming.current && !problemSeen.current) setAnnouncement("Numbers updated.");
  }, [answer.status]);
  const value = answer.status === "ready" ? answer.value : answer.status === "working" ? answer.previous?.value ?? null : null;
  const court = courtFive(view.slots, view.out, (id) => positionOf(index, id));
  const placement: Placement = { floor: court.floor, bench: court.bench };
  const outgoing = view.out === null ? null : playerMap.get(view.out) ?? null;
  const incomingPlayer = view.incoming === null ? null : playerMap.get(view.incoming) ?? null;
  // A player the answer lists as unrated gets the dashed disc; until an answer is in, nobody does.
  const unratedIds = value?.unrated ?? [];
  const outUnrated = view.out !== null && unratedIds.includes(view.out);
  const inUnrated = view.incoming !== null && unratedIds.includes(view.incoming);

  function keep(): void {
    if (view.out === null || view.incoming === null) return;
    const change = replaceSlots(view.slots, [view.out], [view.incoming]);
    const incomingName = nameOf(index, view.incoming);
    focusResultAfterKeep.current = true;
    update({
      team: view.team,
      slots: change.slots,
      out: null,
      incoming: null,
      message: `${incomingName} is on the team now.`,
      kept: true,
    });
  }

  function chooseOut(playerId: number): void {
    update({ ...view, out: playerId, incoming: view.incoming === playerId ? null : view.incoming, message: "", kept: false });
    setAnnouncement(`${nameOf(index, playerId)} goes out.`);
    // The next step is who comes in, so the focus moves there and a screen reader is told who left.
    comingIn.current?.focus();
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
      kept: false,
    });
  }

  const title = team === undefined ? "Swap a player" : `Swap a player on ${cityName(team)}`;

  return (
    <>
      <PageHead
        title={title}
        note={`How good this group should be from here, not how it did in ${files.teams.season}.`}
        main={
          view.out === null ? null : (
            // aria-disabled, not disabled: a disabled button drops focus, and the visitor is still on it.
            <div className={styles.main}>
              <Button
                variant="main"
                aria-disabled={answerWorking}
                onPress={() => (ready ? (answerWorking ? undefined : keep()) : setPicking(true))}
              >
                {ready ? "Keep this swap" : "Choose who comes in"}
              </Button>
            </div>
          )
        }
      >
        <Button onPress={() => setChoosingTeam(true)}>Change team</Button>
        <ShareButton />
      </PageHead>
      {dropped.length === 0 ? null : (
        <div className={teamStyles.dropped}>
          <DroppedNote items={dropped} />
        </div>
      )}
      <Columns>
        <div className={styles.side}>
          <ChoiceBoard
            zones={[FLOOR, BENCH]}
            placement={placement}
            players={players}
            label="Team on the board"
            hint="Tap to take out."
            onChoose={chooseOut}
            onEmptyPress={() => setPicking(true)}
          >
            <Court zone={FLOOR} />
            <Tray zone={BENCH} emptyText="Nobody on the bench" />
          </ChoiceBoard>
          <div className={styles.pair}>
            <div className={styles.seat}>
              <Seat label="Going out" player={outgoing} minutes={minutesOf(view.slots, view.out)} unrated={outUnrated} />
            </div>
            <AriaButton ref={comingIn} className={styles.seat} onPress={() => setPicking(true)}>
              <Seat label="Coming in" player={incomingPlayer} minutes={minutesOf(view.slots, view.out)} unrated={inUnrated} />
            </AriaButton>
          </div>
          <span className={srOnly.srOnly} role="status" aria-live="polite">
            {announcement}
          </span>
          {outgoing !== null && incomingPlayer !== null ? (
            <p className={teamStyles.note}>
              {minutesSentence(incomingPlayer.name, outgoing.name, (minutesOf(view.slots, view.out) ?? 0))}
            </p>
          ) : null}
        </div>
        <div className={teamStyles.result}>
          <Panel label="Change in net rating" busy={answer.status === "working"}>
            <Answer
              state={answer}
              nameOf={(id) => nameOf(index, id)}
              idle={<p>{view.out === null ? "Tap the player who goes out." : "Choose who comes in."}</p>}
              minHeight={0}
              canKeep={() => false}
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
              <p ref={statusLine} role="status" tabIndex={-1} className={teamStyles.note}>
                {view.message}
              </p>
            )}
            {view.kept ? (
              <p className={teamStyles.note}>
                Swap someone else or{" "}
                <Link
                  className={styles.link}
                  href={`/?${encodeTeam({ team: view.team, season: files.teams.season, slots: [...view.slots], floor: [] })}`}
                >
                  open the team in Team builder
                </Link>
                .
              </p>
            ) : null}
          </Panel>
        </div>
      </Columns>
      {value === null ? null : (
        <div className={teamStyles.testNote}>
          <TestNote tiers={value.tiers} ratingFrom={files.meta.ratings.trainSeasons[0]}>
            The range covers how sure the ratings are and how far past projections missed.
          </TestNote>
        </div>
      )}
      <PlayerPicker
        heading="Choose who comes in"
        players={pickerPlayers(files.players.players, onTeam)}
        isOpen={picking}
        onOpenChange={setPicking}
        onPick={(id) => {
          pickedIncoming.current = true;
          update({ ...view, incoming: id, message: "", kept: false });
        }}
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

/** The minutes a player has on the roster, or null when that player is not on it. */
function minutesOf(slots: readonly Slot[], playerId: number | null): number | null {
  return slots.find((s) => s.playerId === playerId)?.minutes ?? null;
}

/** The position as the disc shows it, or "none" in words when it is not known. */
function positionLetters(pos: BoardPlayer["pos"]): string {
  return pos ?? "none";
}

/** One seat of the swap: a disc with the position, the name and minutes, or a dashed ring when nobody is in it. */
function Seat({
  label,
  player,
  minutes,
  unrated,
}: {
  readonly label: string;
  readonly player: BoardPlayer | null;
  readonly minutes: number | null;
  readonly unrated: boolean;
}) {
  return (
    <>
      {player === null ? (
        <span className={styles.ring} aria-hidden="true" />
      ) : (
        <span className={unrated ? `${styles.disc} ${styles.unrated}` : styles.disc} aria-hidden="true">
          {positionLetters(player.pos)}
        </span>
      )}
      <span className={styles.seatText}>
        <span className={styles.seatLabel}>{label}</span>
        {player === null ? (
          <span className={styles.seatEmpty}>Nobody yet.</span>
        ) : (
          <>
            <span className={styles.seatName}>{player.name}</span>
            {minutes === null ? null : <span className={styles.seatMeta}>{plain(minutes, 1)} minutes</span>}
          </>
        )}
      </span>
    </>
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
        rangeWords={() => changeWords(change.change.net)}
      />
      {unrated === null ? null : <p className={teamStyles.note}>{unrated}</p>}
      <BeforeAfter label="Net rating" before={change.before.net} after={change.after.net} domain={domainNet} format={(x) => signed(x, 1)} />
      <BeforeAfter label="Offence, points scored" before={change.before.ortg} after={change.after.ortg} domain={domainOff} format={(x) => plain(x, 1)} />
      <BeforeAfter label="Defence, points allowed (fewer is better)" before={change.before.drtg} after={change.after.drtg} domain={domainDef} format={(x) => plain(x, 1)} />
    </div>
  );
}
