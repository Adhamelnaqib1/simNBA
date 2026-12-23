"use client";

import { OptionList } from "@/components/ui/OptionList";
import { PickerDialog } from "@/components/ui/PickerDialog";

export interface TeamPickerTeam {
  readonly id: number;
  readonly city: string;
  readonly name: string;
  readonly abbr: string;
  /** Shown but not chosen. The reason is written beside the name, as for a player. */
  readonly disabledReason?: string;
}

export interface TeamPickerProps {
  readonly heading: string;
  readonly teams: readonly TeamPickerTeam[];
  readonly current?: number;
  readonly onPick: (teamId: number) => void;
  readonly isOpen: boolean;
  readonly onOpenChange: (open: boolean) => void;
}

/** A plain list of teams in a dialog. */
export function TeamPicker({
  heading,
  teams,
  current,
  onPick,
  isOpen,
  onOpenChange,
}: TeamPickerProps) {
  return (
    <PickerDialog heading={heading} isOpen={isOpen} onOpenChange={onOpenChange}>
      <OptionList
        label="Teams"
        options={teams.map((team) => ({
          key: String(team.id),
          text: `${team.city} ${team.name}`,
          detail: team.abbr,
          ...(team.disabledReason === undefined ? {} : { disabledReason: team.disabledReason }),
        }))}
        current={current === undefined ? undefined : String(current)}
        emptyText="No team to choose."
        onPick={(key) => {
          onPick(Number(key));
          onOpenChange(false);
        }}
      />
    </PickerDialog>
  );
}
