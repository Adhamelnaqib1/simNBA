"use client";

import { useState } from "react";

import { Button } from "@/components/ui/Button";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { LoadState } from "@/components/ui/LoadState";
import { MinutesSlider } from "@/components/ui/MinutesSlider";
import { PlayerPicker } from "@/components/ui/PlayerPicker";
import { SeasonPicker } from "@/components/ui/SeasonPicker";
import { TeamPicker, type TeamPickerTeam } from "@/components/ui/TeamPicker";
import type { Player } from "@/lib/data/types";

import styles from "./page.module.css";

export interface PickerDemoProps {
  readonly players: readonly Player[];
  /** Pairs of player id and the reason that player cannot be picked. */
  readonly unavailable: readonly (readonly [number, string])[];
  readonly teams: readonly TeamPickerTeam[];
  readonly seasons: readonly string[];
}

/** Opens each picker from a button, so the focus path into the dialog and back can be tested. */
export function PickerDemo({ players, unavailable, teams, seasons }: PickerDemoProps) {
  const [open, setOpen] = useState<"player" | "season" | "team" | null>(null);
  const [picked, setPicked] = useState("nothing yet");
  const unavailableMap = new Map(unavailable);
  return (
    <div className={styles.block}>
      <div className={styles.row}>
        <Button variant="main" onPress={() => setOpen("player")}>
          Add a player
        </Button>
        <Button onPress={() => setOpen("season")}>Pick a season</Button>
        <Button onPress={() => setOpen("team")}>Pick a team</Button>
      </div>
      <p className={styles.note} aria-live="polite">
        Picked: {picked}
      </p>
      <PlayerPicker
        heading="Add a player"
        players={players}
        unavailable={unavailableMap}
        isOpen={open === "player"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "player" : null)}
        onPick={(id) => setPicked(`player ${id}`)}
      />
      <SeasonPicker
        heading="Pick a season"
        seasons={seasons}
        current="2025-26"
        isOpen={open === "season"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "season" : null)}
        onPick={(season) => setPicked(`season ${season}`)}
      />
      <TeamPicker
        heading="Pick a team"
        teams={teams}
        current={1}
        isOpen={open === "team"}
        onOpenChange={(isOpen) => setOpen(isOpen ? "team" : null)}
        onPick={(id) => setPicked(`team ${id}`)}
      />
    </div>
  );
}

/** A minutes slider that keeps its value, so the keys can be tested. */
export function MinutesDemo() {
  const [minutes, setMinutes] = useState(24);
  return <MinutesSlider playerName="Mateo Ñúñez-Ruiz" minutes={minutes} onChange={setMinutes} />;
}

/** A load state that fails once and then gives way to a result, so Retry can be tested. */
export function RetryDemo() {
  const [failing, setFailing] = useState(true);
  if (failing) {
    return <LoadState state="error" onRetry={() => setFailing(false)} minHeight={120} />;
  }
  return <DroppedNote items={[{ text: "Retry worked" }]} />;
}

/** Every button state side by side: main and quiet, each with and without disabled. */
export function ButtonDemo() {
  return (
    <div className={styles.row}>
      <Button variant="main">Main action</Button>
      <Button variant="main" isDisabled>
        Main, disabled
      </Button>
      <Button>Quiet action</Button>
      <Button isDisabled>Quiet, disabled</Button>
    </div>
  );
}
