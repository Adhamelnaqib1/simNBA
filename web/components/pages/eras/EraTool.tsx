"use client";

import { useMemo, useState } from "react";

import { Answer, Panel, PageHead, ShareButton } from "@/components/pages/frame";
import { SeasonChoice } from "@/components/pages/eras/SeasonChoice";
import { SeasonStrip } from "@/components/pages/eras/SeasonStrip";
import { EraResult } from "@/components/pages/eras/EraResult";
import { TestNote } from "@/components/ui/TestNote";
import {
  defaultsFor,
  eraBands,
  eraCaption,
  headNote,
  headTitle,
  pickerDetails,
  playerSpan,
  seasonHelp,
  seasonsEndSentence,
  swapAllowed,
} from "@/components/pages/eras/eraLogic";
import styles from "@/components/pages/eras/EraTool.module.css";
import { Button } from "@/components/ui/Button";
import { DroppedNote, type DroppedItem } from "@/components/ui/DroppedNote";
import { PlayerPicker, type PickerPlayer } from "@/components/ui/PlayerPicker";
import { useAnswer } from "@/lib/results/useAnswer";
import type { PageSource } from "@/lib/results/source";
import type { EraIndex, EraPlayersFile, Meta } from "@/lib/data/types";
import { type Dropped, type EraState, encodeEra } from "@/lib/state/url";

/** The files the Era machine reads before it draws. */
export interface EraFiles {
  readonly meta: Meta;
  readonly index: EraIndex;
  readonly players: EraPlayersFile;
}

export interface EraToolProps {
  readonly source: PageSource;
  readonly files: EraFiles;
  /** The state the address held when the page opened (or when it last changed from outside). */
  readonly initial: EraState;
  readonly dropped: readonly Dropped[];
  /** Writes the state into the address. */
  readonly write: (state: EraState) => void;
}

type Open = "player" | "from" | "to" | null;

/** The Era machine: choose a player and two seasons, see the player's numbers moved to the other season. */
export function EraTool({ source, files, initial, dropped, write }: EraToolProps) {
  const { index, players } = files;
  const seasons = index.seasons;
  const [state, setState] = useState<EraState>(initial);
  const [open, setOpen] = useState<Open>(null);

  const byId = useMemo(() => new Map(players.players.map((p) => [p.id, p])), [players]);
  const player = state.player === null ? undefined : byId.get(state.player);
  const nameOf = (id: number): string => byId.get(id)?.name ?? "A player";
  const fromPos = state.from === null ? null : seasons.indexOf(state.from);
  const toPos = state.to === null ? null : seasons.indexOf(state.to);
  const complete = player !== undefined && state.from !== null && state.to !== null;

  const key = encodeEra(state);
  const answer = useAnswer(
    complete ? (signal) => source.engine.era(state, signal) : null,
    key,
  );
  // An old answer stays on screen only for the same player; its key says which seasons it is for.
  const keepsSamePlayer = (previousKey: string): boolean =>
    previousKey.split("&").includes(`p=${state.player}`);
  const shown =
    answer.status === "ready"
      ? { key, value: answer.value }
      : answer.status === "working" && answer.previous !== null && keepsSamePlayer(answer.previous.key)
        ? answer.previous
        : null;

  function update(next: EraState): void {
    setState(next);
    write(next);
  }

  function choosePlayer(id: number): void {
    const chosen = byId.get(id);
    if (chosen === undefined) return;
    const defaults = defaultsFor(chosen, index);
    update({
      player: id,
      from: seasons[Math.max(...chosen.seasons)] ?? null,
      to: seasons[defaults.to] ?? null,
    });
  }

  function swapSeasons(): void {
    if (player === undefined || fromPos === null || toPos === null) return;
    if (!swapAllowed(player, fromPos, toPos)) return;
    update({ ...state, from: state.to, to: state.from });
  }

  const endSentence = seasonsEndSentence(index, files.meta.latestSeason);
  const details = pickerDetails(players.players, index.seasons);
  const pickerPlayers: PickerPlayer[] = players.players.map((p) => ({
    id: p.id,
    name: p.name,
    detail: details.get(p.id) ?? playerSpan(p, index),
  }));
  const playedSeasons = (player?.seasons ?? []).map((i) => seasons[i] ?? "").reverse();
  const help = [seasonHelp(seasons), endSentence]
    .filter((line): line is string => line !== null && line !== "")
    .join(" ");
  const droppedItems: DroppedItem[] = dropped.map((d) => ({
    text: d.text,
    ...(d.playerId === null ? {} : { playerName: nameOf(d.playerId) }),
  }));
  const canSwap =
    player !== undefined && fromPos !== null && toPos !== null && swapAllowed(player, fromPos, toPos);
  const name = player?.name ?? "";

  return (
    <>
      <div className={styles.stack}>
      <PageHead
        title={headTitle(
          player === undefined ? null : name,
          state.from,
          state.to,
          answer.status === "problem",
        )}
        note={headNote(complete ? state.from : null, complete ? state.to : null)}
      >
        <ShareButton />
        {canSwap ? <Button onPress={swapSeasons}>Swap seasons</Button> : null}
      </PageHead>
      <DroppedNote items={droppedItems} />
      <Panel label="Choose the player and seasons">
        <div className={styles.choices}>
          <Button onPress={() => setOpen("player")}>
            <span className={styles.caption}>Player</span>
            <span className={styles.value}>{player?.name ?? "Choose a player"}</span>
          </Button>
          <Button
            isDisabled={player === undefined}
            onPress={() => setOpen("from")}
          >
            <span className={styles.caption}>Season played</span>
            <span className={styles.value}>{state.from ?? "Choose a season"}</span>
          </Button>
          <Button
            isDisabled={player === undefined}
            onPress={() => setOpen("to")}
          >
            <span className={styles.caption}>Move to</span>
            <span className={styles.value}>{state.to ?? "Choose a season"}</span>
          </Button>
        </div>
        {player === undefined ? (
          <p className={styles.idle}>Choose a player and two seasons.</p>
        ) : (
          <SeasonStrip
            seasons={seasons}
            bands={eraBands(index)}
            played={player?.seasons ?? []}
            from={fromPos}
            to={toPos}
            onTarget={(i) => update({ ...state, to: seasons[i] ?? null })}
          />
        )}
        {endSentence === null ? null : <p className={styles.note}>{endSentence}</p>}
      </Panel>
      <Panel label="Era result">
        <Answer
          state={answer}
          nameOf={nameOf}
          idle={null}
          minHeight={160}
          canKeep={keepsSamePlayer}
        >
          {(value) => (
            <EraResult
              answer={value}
              tests={files.meta.tests}
              caption={shown === null ? "" : eraCaption(shown.key, nameOf)}
            />
          )}
        </Answer>
      </Panel>
      {shown === null ? null : <TestNote tiers={shown.value.tiers} />}
      </div>
      <PlayerPicker
        heading="Choose a player"
        players={pickerPlayers}
        isOpen={open === "player"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "player" : null)}
        onPick={choosePlayer}
      />
      <SeasonChoice
        heading="Choose the season played"
        seasons={playedSeasons}
        current={state.from}
        help={help}
        isOpen={open === "from"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "from" : null)}
        onPick={(season) => update({ ...state, from: season })}
      />
      <SeasonChoice
        heading="Choose the season to move to"
        seasons={[...seasons].reverse()}
        current={state.to}
        help={help}
        isOpen={open === "to"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "to" : null)}
        onPick={(season) => update({ ...state, to: season })}
      />
    </>
  );
}
