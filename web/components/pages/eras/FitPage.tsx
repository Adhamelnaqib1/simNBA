"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Answer, PageHead, Panel, ShareButton, WithData } from "@/components/pages/frame";
import { TestNote } from "@/components/ui/TestNote";
import { cityName } from "@/components/ui/teamCity";
import {
  fitDomain,
  fitLead,
  fitPickerDetail,
  fitPickerPlayers,
  fitValue,
  fitVerdict,
  keepsFitAnswer,
  latestValue,
  rangeReading,
} from "@/components/pages/eras/fitLogic";
import { addressIsBare, fitExample, opensWithExample } from "@/components/pages/eras/example";
import { statName } from "@/components/pages/eras/eraLogic";
import { Button } from "@/components/ui/Button";
import { DroppedNote, type DroppedItem } from "@/components/ui/DroppedNote";
import { PlayerPicker, type PickerPlayer } from "@/components/ui/PlayerPicker";
import { sharedNames } from "@/components/ui/playerDetail";
import { RangeTable, type RangeRow } from "@/components/ui/RangeTable";
import { TeamPicker, type TeamPickerTeam } from "@/components/ui/TeamPicker";
import type { FitFile, Meta, PlayersFile, TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { FitAnswer } from "@/lib/results/types";
import { useAnswer } from "@/lib/results/useAnswer";
import { type Dropped, type FitState, decodeFit, encodeFit, type KnownIds } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";

import styles from "@/components/pages/eras/FitPage.module.css";

export interface FitPageProps {
  readonly source: PageSource;
}

interface FitFiles {
  readonly meta: Meta;
  readonly players: PlayersFile;
  readonly teams: TeamsFile;
  /** The example the page opens with on a bare address; null with any part in the address, or when the data is missing. */
  readonly example: FitState | null;
  /** The fit file as read on a bare address, where the page waited for it; null when the tool reads it itself. */
  readonly fitLoaded: { readonly fit: FitFile | null } | null;
}

/**
 * The page waits for the fit data only on a bare address, where the example needs it. A failed read
 * leaves no example, and the page opens as it did before the example, with the picker reading again.
 */
async function loadFitFiles(source: PageSource): Promise<FitFiles> {
  const bare = addressIsBare(typeof window === "undefined" ? "" : window.location.search);
  const [meta, players, teams] = await Promise.all([
    source.data.loadMeta(),
    source.data.loadPlayers(),
    source.data.loadTeams(),
  ]);
  if (!bare) return { meta, players, teams, example: null, fitLoaded: null };
  const [field, fit] = await Promise.all([
    source.data.loadField().catch(() => null),
    source.data.loadFit().catch(() => null),
  ]);
  const example =
    field === null || fit === null
      ? null
      : fitExample(field, teams, new Set(fit.players.map((p) => p.playerId)));
  return { meta, players, teams, example, fitLoaded: { fit } };
}

function knownFor(files: FitFiles): KnownIds {
  return {
    players: new Set(files.players.players.map((p) => p.id)),
    eraPlayers: new Set(),
    teams: new Set(files.teams.teams.map((t) => t.id)),
    seasons: new Set(),
  };
}

/** The result for one player and team: one table for offence and one for defence, on one scale. */
function FitResult({ answer, title }: { readonly answer: FitAnswer; readonly title: string }) {
  const domain = fitDomain(answer.stats);
  const rowsFor = (side: "o" | "d"): RangeRow[] =>
    answer.stats
      .filter((s) => s.side === side)
      .map((s) => {
        const reading = rangeReading(s.factor);
        return {
          key: `${s.stat}-${side}`,
          cells: {
            change: fitValue(s.factor.point),
            stat: (
              <>
                {statName(s.stat)}
                {reading === null ? null : <span className={styles.reading}>{reading}</span>}
              </>
            ),
          },
          range: s.factor,
          missingText: "no value",
          scale: { domain, format: fitValue, reference: 1 },
        };
      });
  const columns = [
    { id: "stat", label: "Stat", rowHeader: true },
    { id: "change", label: "Change", numeric: true },
  ];
  const scale = { domain, format: fitValue, label: "Range" };
  return (
    <div className={styles.result}>
      <h2 className={styles.title}>{title}</h2>
      <p className={styles.note}>
        Compared with a team of average style.{" "}
        <span className={styles.lineNote}>The line marks no change.</span>
      </p>
      <RangeTable caption="On offence" columns={columns} rows={rowsFor("o")} range={scale} />
      <RangeTable caption="On defence" columns={columns} rows={rowsFor("d")} range={scale} />
    </div>
  );
}

/** The height the result panel keeps before it has shown any numbers. */
const EMPTY_HEIGHT = 320;

/** The System fit page: the verdict first, then a player and a team, then the numbers they give. */
function FitTool({
  source,
  files,
  initial,
  dropped,
  write,
}: {
  readonly source: PageSource;
  readonly files: FitFiles;
  readonly initial: FitState;
  readonly dropped: readonly Dropped[];
  readonly write: (state: FitState) => void;
}) {
  const [state, setState] = useState<FitState>(initial);
  const [open, setOpen] = useState<"player" | "team" | null>(null);
  // The fit data is read once this tool is on screen, so the first view never waits for it. A failed
  // load leaves fit null, so the picker keeps offering every player.
  const [fit, setFit] = useState<FitFile | null>(files.fitLoaded?.fit ?? null);
  const readFit = useCallback((): void => {
    source.data.loadFit().then(setFit, () => undefined);
  }, [source]);
  // Read on the first view only when the page did not read it already.
  const fitLoaded = files.fitLoaded !== null;
  useEffect(() => {
    if (!fitLoaded) readFit();
  }, [fitLoaded, readFit]);
  // What the open picker lists. It is set on opening only, so no row moves under the visitor's finger.
  const [listed, setListed] = useState<FitFile | null>(null);
  function openPlayerPicker(): void {
    setListed(fit);
    if (fit === null) readFit();
    setOpen("player");
  }
  const playerById = useMemo(
    () => new Map(files.players.players.map((p) => [p.id, p])),
    [files],
  );
  const teamById = useMemo(() => new Map(files.teams.teams.map((t) => [t.id, t])), [files]);
  const player = state.player === null ? undefined : playerById.get(state.player);
  const team = state.team === null ? undefined : teamById.get(state.team);
  const nameOf = (id: number): string => playerById.get(id)?.name ?? "A player";
  const complete = player !== undefined && team !== undefined;

  const answer = useAnswer(
    complete ? (signal) => source.engine.fit(state, signal) : null,
    encodeFit(state),
  );

  const latest = latestValue(answer);

  // Another team's numbers go at once, but the panel keeps their height until the new ones come, so
  // nothing below it jumps. The height depends on the width, so it is read, not guessed.
  const resultFrame = useRef<HTMLDivElement>(null);
  const [keptHeight, setKeptHeight] = useState(EMPTY_HEIGHT);

  function update(next: FitState): void {
    setKeptHeight(resultFrame.current?.offsetHeight ?? EMPTY_HEIGHT);
    setState(next);
    write(next);
  }

  const shared = sharedNames(files.players.players);
  const pickerPlayers: PickerPlayer[] = fitPickerPlayers(files.players.players, listed).map((p) => ({
    id: p.id,
    name: p.name,
    detail: fitPickerDetail(p, shared.has(p.name)),
  }));
  const pickerTeams: TeamPickerTeam[] = files.teams.teams.map((t) => ({
    id: t.id,
    city: t.city,
    name: t.name,
    abbr: t.abbr,
  }));
  const droppedItems: DroppedItem[] = dropped.map((d) => ({
    text: d.text,
    ...(d.playerId === null ? {} : { playerName: nameOf(d.playerId) }),
  }));
  const resultTitle =
    player === undefined || team === undefined
      ? "What team style would do to a player's numbers"
      : `What team style would do to ${player.name}'s numbers on ${cityName(team)}`;

  return (
    <div className={styles.stack}>
      <PageHead title="System fit">
        <ShareButton />
      </PageHead>
      <section aria-label="The verdict" className={styles.verdict}>
        <p className={styles.lead}>{fitLead(files.meta.styleTest)}</p>
        <p className={styles.line}>{fitVerdict(files.meta.styleTest)}</p>
      </section>
      <DroppedNote items={droppedItems} />
      <Panel label="Choose a player and a team">
        <div className={styles.choices}>
          <Button onPress={openPlayerPicker}>
            <span className={styles.caption}>Player</span>
            <span className={styles.value}>{player?.name ?? "Choose a player"}</span>
          </Button>
          <Button onPress={() => setOpen("team")}>
            <span className={styles.caption}>Team</span>
            <span className={styles.value}>{team === undefined ? "Choose a team" : cityName(team)}</span>
          </Button>
        </div>
        <p className={fit === null ? `${styles.pickNote} ${styles.waiting}` : styles.pickNote}>
          Only players with enough data are listed.
        </p>
      </Panel>
      <Panel label="System fit result">
        <div ref={resultFrame}>
          <Answer
            state={answer}
            nameOf={nameOf}
            idle={<p>Choose a player and a team to see the numbers.</p>}
            minHeight={answer.status === "working" ? keptHeight : EMPTY_HEIGHT}
            canKeep={(previous) => keepsFitAnswer(previous, state)}
          >
            {(value) => <FitResult answer={value} title={resultTitle} />}
          </Answer>
        </div>
      </Panel>
      <PlayerPicker
        heading="Choose a player"
        players={pickerPlayers}
        isOpen={open === "player"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "player" : null)}
        onPick={(id) => update({ ...state, player: id })}
      />
      <TeamPicker
        heading="Choose a team"
        teams={pickerTeams}
        current={state.team ?? undefined}
        isOpen={open === "team"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "team" : null)}
        onPick={(id) => update({ ...state, team: id })}
      />
      {latest === null ? null : <TestNote tiers={latest.tiers} />}
    </div>
  );
}

function FitRoute({ source, files }: { readonly source: PageSource; readonly files: FitFiles }) {
  const known = useMemo(() => knownFor(files), [files]);
  // Judged at every reading of the address, so Back to a link shows the link and not the example.
  // The example is not written, so the address stays bare until the reader chooses something.
  const decode = (text: string, keys: KnownIds) => opensWithExample(decodeFit(text, keys), text, files.example);
  const link = useLinkState(decode, encodeFit, known);
  return (
    <FitTool
      key={link.epoch}
      source={source}
      files={files}
      initial={link.initial}
      dropped={link.dropped}
      write={link.write}
    />
  );
}

/** The System fit page. Give it the site's source, or a test source with sample numbers. */
export function FitPage({ source }: FitPageProps) {
  return (
    <WithData load={() => loadFitFiles(source)} loadKey="fit" minHeight={480}>
      {(files) => <FitRoute source={source} files={files} />}
    </WithData>
  );
}
