import type { Metadata } from "next";

import { BigFigure } from "@/components/ui/BigFigure";
import { ProblemNote } from "@/components/ui/ProblemNote";
import { RangeMark } from "@/components/ui/RangeMark";
import { RangeTable } from "@/components/ui/RangeTable";
import { TestNote } from "@/components/ui/TestNote";
import { LoadState } from "@/components/ui/LoadState";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { BeforeAfter, MarginHistogram, TeamField } from "@/components/charts";
import { plain, signed } from "@/components/ui/format";
import { sampleEngine, SAMPLE_NOTE } from "@/tests/fixtures/sampleEngine";
import fieldFile from "@/tests/fixtures/data/field.json";
import playersFile from "@/tests/fixtures/data/players.json";
import teamsFile from "@/tests/fixtures/data/teams.json";
import type { FieldFile, Player, PlayersFile, TeamsFile } from "@/lib/data/types";
import type { Outcome, Problem } from "@/lib/results/types";

import { ButtonDemo, MinutesDemo, PickerDemo, RetryDemo } from "./Demos";
import styles from "./page.module.css";

// Test page: sample numbers only. Kept out of search and out of the normal build.
export const metadata: Metadata = {
  title: "Range mark, dot field, histogram, picker and notes",
  robots: "noindex",
};

const field = fieldFile as FieldFile;
const players = (playersFile as PlayersFile).players as Player[];
const teams = (teamsFile as TeamsFile).teams;
const SCALE: readonly [number, number] = [-25, 25];
const SEASONS = ["2025-26", "2024-25", "2023-24", "2022-23"];

function nameOf(playerId: number): string {
  return players.find((player) => player.id === playerId)?.name ?? "this player";
}

/** The sample answer's value, or the problem it reports. The sample engine never fails here. */
function answered<T>(outcome: Outcome<T>): T | Problem {
  return outcome.ok ? outcome.value : outcome.problem;
}

/** The test page: each shared part in each state, with sample numbers from the sample engine. */
export default async function UiPartsPage() {
  const signal = new AbortController().signal;
  const roster = teams[0]?.roster ?? [];
  const rival = teams[1]?.roster ?? [];
  const teamAnswer = answered(
    await sampleEngine.team({ team: 1, slots: roster, floor: [] }, signal),
  );
  const swap = answered(
    await sampleEngine.swap({ team: 1, slots: roster, out: 101, in: 104 }, signal),
  );
  const simulated = answered(
    await sampleEngine.simulate(
      { home: { team: 1, slots: roster }, away: { team: 2, slots: rival }, seed: 42 },
      signal,
    ),
  );
  const teamsOptions = teams.map((team) => ({ id: team.id, city: team.city, name: team.name, abbr: team.abbr }));

  return (
    <>
      <h1>Range mark, dot field, histogram, picker and notes</h1>
      <p>Sample numbers. Every number on this page is made up to test the look. It is not model output.</p>

      <section className={styles.section}>
        <h2>Range mark</h2>
        <ul className={styles.list}>
          <li className={styles.item}>
            <span className={styles.label}>Likely range, with a reference line at zero</span>
            <RangeMark estimate={{ point: 3.2, lo: -1.1, hi: 7.5 }} domain={SCALE} format={signed} reference={0} />
          </li>
          <li className={styles.item}>
            <span className={styles.label}>The second team</span>
            <RangeMark estimate={{ point: -4.4, lo: -9.8, hi: 0.6 }} domain={SCALE} format={signed} tone="other" />
          </li>
          <li className={styles.item}>
            <span className={styles.label}>Ends off the scale keep their true values</span>
            <RangeMark estimate={{ point: -21, lo: -27.5, hi: -14 }} domain={SCALE} format={signed} />
          </li>
          <li className={styles.item}>
            <span className={styles.label}>No rating, said in words</span>
            <RangeMark estimate={null} domain={SCALE} format={signed} />
          </li>
          <li className={styles.item}>
            <span className={styles.label}>Without the ends</span>
            <RangeMark estimate={{ point: 1, lo: 0, hi: 2 }} domain={SCALE} format={signed} showEnds={false} />
          </li>
        </ul>
      </section>

      <section className={styles.section}>
        <h2>Range table and the big figure</h2>
        {typeof teamAnswer === "object" && "kind" in teamAnswer ? (
          <ProblemNote problem={teamAnswer} nameOf={nameOf} />
        ) : (
          <>
            <BigFigure label="This team, net rating per 100 possessions" estimate={teamAnswer.ratings.net} format={signed} />
            <div className={styles.wide}>
              <RangeTable
                caption="Players on the sample roster"
                columns={[{ label: "Position" }, { label: "Minutes", numeric: true }]}
                rows={teamAnswer.players.map((entry) => {
                  const player = players.find((p) => p.id === entry.playerId);
                  const slot = roster.find((s) => s.playerId === entry.playerId);
                  return {
                    key: String(entry.playerId),
                    header: player?.name ?? "Unknown player",
                    cells: [player?.pos ?? "no position", plain(slot?.minutes ?? 0)],
                    range: entry.impact,
                  };
                })}
                range={{ label: "Likely range per 100 possessions", domain: SCALE, format: signed, reference: 0 }}
              />
            </div>
          </>
        )}
      </section>

      <section className={styles.section}>
        <h2>Team field</h2>
        {typeof teamAnswer === "object" && "kind" in teamAnswer ? null : (
          <TeamField seasons={field.seasons} estimate={teamAnswer.ratings.net} value="net" />
        )}
      </section>

      <section className={styles.section}>
        <h2>Margin histogram</h2>
        {typeof simulated === "object" && "kind" in simulated ? null : (
          <MarginHistogram
            margins={simulated.margins}
            homeName="Kestrels"
            awayName="Lanterns"
            margin={simulated.margin}
          />
        )}
      </section>

      <section className={styles.section}>
        <h2>Before and after</h2>
        {typeof swap === "object" && "kind" in swap ? null : (
          <BeforeAfter before={swap.before.net} after={swap.after.net} domain={SCALE} format={signed} />
        )}
      </section>

      <section className={styles.section}>
        <h2>Pickers</h2>
        <PickerDemo
          players={players}
          unavailable={[[101, "Already on this team"]]}
          teams={teamsOptions}
          seasons={SEASONS}
        />
      </section>

      <section className={styles.section}>
        <h2>Minutes</h2>
        <MinutesDemo />
      </section>

      <section className={styles.section}>
        <h2>Buttons</h2>
        <ButtonDemo />
      </section>

      <section className={styles.section}>
        <h2>Notes</h2>
        <TestNote tiers={["pbp", "rotation", "box"]}>The range counts game luck and past misses.</TestNote>
        <DroppedNote items={[{ text: "The second team is not on this season" }, { text: "Minutes were out of range", playerName: "Ty Harlow" }]} />
        <ul className={styles.list}>
          <li><ProblemNote problem={{ kind: "not_connected" }} nameOf={nameOf} /></li>
          <li><ProblemNote problem={{ kind: "minutes_total", total: 236 }} nameOf={nameOf} /></li>
          <li><ProblemNote problem={{ kind: "minutes_player", playerId: 103, minutes: 52 }} nameOf={nameOf} /></li>
          <li><ProblemNote problem={{ kind: "too_few_players", count: 3 }} nameOf={nameOf} /></li>
          <li><ProblemNote problem={{ kind: "not_recorded", season: "1995-96" }} nameOf={nameOf} /></li>
        </ul>
      </section>

      <section className={styles.section}>
        <h2>Load states</h2>
        <LoadState state="loading" minHeight={120} />
        <LoadState state="notConnected" minHeight={120} />
        <LoadState state="empty" minHeight={120} />
        <RetryDemo />
      </section>

      <p className={styles.note}>{SAMPLE_NOTE}</p>
    </>
  );
}
