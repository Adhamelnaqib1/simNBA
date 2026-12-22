"use client";

import { OptionList } from "@/components/ui/OptionList";
import { PickerDialog } from "@/components/ui/PickerDialog";

export interface SeasonPickerProps {
  readonly heading: string;
  /** Seasons to choose from, newest first. */
  readonly seasons: readonly string[];
  readonly current?: string;
  readonly onPick: (season: string) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** A plain list of seasons in a dialog. */
export function SeasonPicker({
  heading,
  seasons,
  current,
  onPick,
  isOpen,
  onOpenChange,
}: SeasonPickerProps) {
  return (
    <PickerDialog heading={heading} isOpen={isOpen} onOpenChange={onOpenChange}>
      <OptionList
        label="Seasons"
        options={seasons.map((season) => ({
          key: season,
          text: season,
          ...(season === current ? { detail: "Current" } : {}),
        }))}
        emptyText="No season to choose."
        onPick={(season) => {
          onPick(season);
          onOpenChange(false);
        }}
      />
    </PickerDialog>
  );
}
