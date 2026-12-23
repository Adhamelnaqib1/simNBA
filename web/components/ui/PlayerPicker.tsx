"use client";

import { type KeyboardEvent, useMemo, useRef, useState } from "react";
import { Input, Label, SearchField } from "react-aria-components";

import { Button } from "@/components/ui/Button";
import { count } from "@/components/ui/format";
import { OptionList, type Option } from "@/components/ui/OptionList";
import { PickerDialog } from "@/components/ui/PickerDialog";
import { searchNames } from "@/components/ui/search";

import styles from "./PlayerPicker.module.css";

/** The rows a player can be picked from; a row shown disabled is skipped by the arrow keys. */
const PICKABLE = '[role="option"]:not([aria-disabled="true"])';

/** Most matches drawn at once. The rest are counted, so a short search is always quick. */
export const SHOWN_MATCHES = 60;

/** A player as the picker lists them. A page can tell two players of one name apart by `detail`. */
export interface PickerPlayer {
  readonly id: number;
  readonly name: string;
  /** A second line in words, from `playerDetail` or the page's own text. */
  readonly detail: string;
  /** Shown but not chosen; the reason is written beside the name. */
  readonly disabledReason?: string;
}

export interface PlayerPickerProps {
  readonly heading: string;
  readonly players: readonly PickerPlayer[];
  readonly onPick: (playerId: number) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
  /** One quiet line under the match count, for example where the list's players come from. */
  readonly note?: string;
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
export function PlayerPicker({
  heading,
  players,
  onPick,
  isOpen,
  onOpenChange,
  note,
}: PlayerPickerProps) {
  const [query, setQuery] = useState("");
  const { options, total } = useMemo(() => optionsFor(players, query), [players, query]);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const close = (open: boolean): void => {
    if (!open) setQuery("");
    onOpenChange(open);
  };
  const pick = (key: string): void => {
    onPick(Number(key));
    close(false);
  };
  // Enter picks only when one player is left: with more, the reader chooses from the list.
  const onSearchKey = (event: KeyboardEvent<HTMLInputElement>): void => {
    // The first row that can be picked, not the list itself: the list would return to the row it
    // last had, and a disabled row is not something ArrowDown should land on.
    const firstPickable = listRef.current?.querySelector<HTMLElement>(PICKABLE);
    if (event.key === "ArrowDown" && firstPickable) {
      event.preventDefault();
      firstPickable.focus();
    }
    const [only] = options;
    if (event.key === "Enter" && only !== undefined && options.length === 1) {
      if (only.disabledReason !== undefined) return;
      event.preventDefault();
      pick(only.key);
    }
  };
  // ArrowUp on the first option that can be picked goes back to the search box, as in a combo box.
  const onListKey = (event: KeyboardEvent<HTMLDivElement>): void => {
    const first = listRef.current?.querySelector(PICKABLE);
    if (event.key === "ArrowUp" && first !== null && event.target === first) {
      event.preventDefault();
      inputRef.current?.focus();
    }
  };
  return (
    <PickerDialog heading={heading} isOpen={isOpen} onOpenChange={close}>
      <SearchField className={styles.search} value={query} onChange={setQuery} autoFocus>
        <Label>Search players</Label>
        <Input
          ref={inputRef}
          className={styles.input}
          placeholder="Type a name"
          onKeyDown={onSearchKey}
        />
      </SearchField>
      <p className={styles.count} aria-live="polite">
        {total === 0
          ? `No player matches "${query.trim()}".`
          : `${count(total)} ${total === 1 ? "player matches" : "players match"}.`}
        {total > SHOWN_MATCHES
          ? ` Showing the first ${count(SHOWN_MATCHES)}. Type more letters to narrow the list.`
          : ""}
      </p>
      {note === undefined ? null : <p className={styles.note}>{note}</p>}
      {total === 0 ? <Button onPress={() => setQuery("")}>Clear search</Button> : null}
      <div className={styles.pick} onKeyDown={onListKey}>
        <OptionList
          label="Players"
          options={options}
          emptyText="No player to choose."
          autoFocus={false}
          listRef={listRef}
          onPick={pick}
        />
      </div>
    </PickerDialog>
  );
}
