"use client";

import { useMemo, useState } from "react";
import { Input, Label, SearchField } from "react-aria-components";

import { Button } from "@/components/ui/Button";
import { plain } from "@/components/ui/format";
import { PickerDialog } from "@/components/ui/PickerDialog";
import { OptionList, type Option } from "@/components/ui/OptionList";
import { searchNames } from "@/components/ui/search";
import type { Player } from "@/lib/data/types";

import styles from "./PlayerPicker.module.css";

/** Most matches drawn at once. The rest are counted, so a short search is always quick. */
export const SHOWN_MATCHES = 60;

export interface PlayerPickerProps {
  readonly heading: string;
  readonly players: readonly Player[];
  /** Players who cannot be picked, with the reason, keyed by player id. */
  readonly unavailable?: ReadonlyMap<number, string>;
  readonly onPick: (playerId: number) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** Where a player stands for the list: the position, then whether he has a rating. */
function detailOf(player: Player): string {
  const position = player.pos ?? "no position";
  return player.draw === null ? `${position}, no rating` : position;
}

/** The first `SHOWN_MATCHES` options, and the words that say how many matches are left out. */
export function optionsFor(
  players: readonly Player[],
  query: string,
  unavailable: ReadonlyMap<number, string>,
): { options: Option[]; total: number } {
  const matches = searchNames(players, query);
  const options = matches.slice(0, SHOWN_MATCHES).map((player) => {
    const reason = unavailable.get(player.id);
    const option: Option = {
      key: String(player.id),
      text: player.name,
      detail: detailOf(player),
      ...(reason === undefined ? {} : { disabledReason: reason }),
    };
    return option;
  });
  return { options, total: matches.length };
}

/** Pick one player from a searchable list in a dialog. */
export function PlayerPicker({
  heading,
  players,
  unavailable = new Map<number, string>(),
  onPick,
  isOpen,
  onOpenChange,
}: PlayerPickerProps) {
  const [query, setQuery] = useState("");
  const { options, total } = useMemo(
    () => optionsFor(players, query, unavailable),
    [players, query, unavailable],
  );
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
          : `${plain(total, 0)} ${total === 1 ? "player matches" : "players match"}.`}
        {total > SHOWN_MATCHES
          ? ` Showing the first ${SHOWN_MATCHES}. Type more letters to narrow the list.`
          : ""}
      </p>
      {total === 0 ? (
        <Button onPress={() => setQuery("")}>Clear search</Button>
      ) : null}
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
