"use client";

import { useMemo, useState } from "react";
import { Input, Label, SearchField } from "react-aria-components";

import { Button } from "@/components/ui/Button";
import { count } from "@/components/ui/format";
import { OptionList, type Option } from "@/components/ui/OptionList";
import { PickerDialog } from "@/components/ui/PickerDialog";
import { searchNames } from "@/components/ui/search";
import type { Player } from "@/lib/data/types";

import styles from "./PlayerPicker.module.css";

/** Most matches drawn at once. The rest are counted, so a short search is always quick. */
export const SHOWN_MATCHES = 60;

/** A player as the picker lists him. A page can tell two players of one name apart by `detail`. */
export interface PickerPlayer {
  readonly id: number;
  readonly name: string;
  /** A second line in words, from `playerDetail` or the page's own text. */
  readonly detail: string;
  /** Shown but not chosen; the reason is written beside the name. */
  readonly disabledReason?: string;
}

/** The detail line for a player: his position, and "no rating" when he has none. */
export function playerDetail(player: Player): string {
  const position = player.pos ?? "no position";
  return player.draw === null ? `${position}, no rating` : position;
}

export interface PlayerPickerProps {
  readonly heading: string;
  readonly players: readonly PickerPlayer[];
  readonly onPick: (playerId: number) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** The first `SHOWN_MATCHES` options, and the number of matches in all. */
export function optionsFor(
  players: readonly PickerPlayer[],
  query: string,
): { options: Option[]; total: number } {
  const matches = searchNames(players, query);
  const options = matches.slice(0, SHOWN_MATCHES).map((player) => ({
    key: String(player.id),
    text: player.name,
    detail: player.detail,
    ...(player.disabledReason === undefined ? {} : { disabledReason: player.disabledReason }),
  }));
  return { options, total: matches.length };
}

/** Pick one player from a searchable list in a dialog. The search box takes focus on open. */
export function PlayerPicker({ heading, players, onPick, isOpen, onOpenChange }: PlayerPickerProps) {
  const [query, setQuery] = useState("");
  const { options, total } = useMemo(() => optionsFor(players, query), [players, query]);
  const close = (open: boolean): void => {
    if (!open) setQuery("");
    onOpenChange(open);
  };
  return (
    <PickerDialog heading={heading} isOpen={isOpen} onOpenChange={close}>
      <SearchField className={styles.search} value={query} onChange={setQuery} autoFocus>
        <Label>Search players</Label>
        <Input className={styles.input} placeholder="Type a name" />
      </SearchField>
      <p className={styles.count} aria-live="polite">
        {total === 0
          ? `No player matches "${query.trim()}".`
          : `${count(total)} ${total === 1 ? "player matches" : "players match"}.`}
        {total > SHOWN_MATCHES
          ? ` Showing the first ${count(SHOWN_MATCHES)}. Type more letters to narrow the list.`
          : ""}
      </p>
      {total === 0 ? <Button onPress={() => setQuery("")}>Clear search</Button> : null}
      <OptionList
        label="Players"
        options={options}
        emptyText="No player to choose."
        onPick={(key) => {
          onPick(Number(key));
          close(false);
        }}
      />
    </PickerDialog>
  );
}
