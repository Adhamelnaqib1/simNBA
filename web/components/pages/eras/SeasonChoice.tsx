"use client";

import { OptionList } from "@/components/ui/OptionList";
import { PickerDialog } from "@/components/ui/PickerDialog";
import styles from "@/components/pages/eras/SeasonChoice.module.css";

export interface SeasonChoiceProps {
  readonly heading: string;
  /** Seasons to choose from, newest first. */
  readonly seasons: readonly string[];
  readonly current: string | null;
  /** One line under the heading, for example why a season is missing from the list. */
  readonly help: string;
  readonly onPick: (season: string) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** A list of seasons in a dialog, with the help line the list needs. */
export function SeasonChoice({
  heading,
  seasons,
  current,
  help,
  onPick,
  isOpen,
  onOpenChange,
}: SeasonChoiceProps) {
  return (
    <PickerDialog heading={heading} isOpen={isOpen} onOpenChange={onOpenChange}>
      {help === "" ? null : <p className={styles.help}>{help}</p>}
      <OptionList
        label="Seasons"
        options={seasons.map((season) => ({ key: season, text: season }))}
        current={current ?? undefined}
        emptyText="No season to choose."
        onPick={(season) => {
          onPick(season);
          onOpenChange(false);
        }}
      />
    </PickerDialog>
  );
}
