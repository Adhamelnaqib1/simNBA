import type { Metadata } from "next";

import { BigFigure } from "@/components/ui/BigFigure";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { LoadState } from "@/components/ui/LoadState";
import type { PickerPlayer } from "@/components/ui/PlayerPicker";
import { playerDetail, sharedNames } from "@/components/ui/playerDetail";
import { ProblemNote } from "@/components/ui/ProblemNote";
import { RangeMark } from "@/components/ui/RangeMark";
import { RangeTable } from "@/components/ui/RangeTable";
import { TestNote } from "@/components/ui/TestNote";
import { BeforeAfter, MarginHistogram, TeamField } from "@/components/charts";
import { plain, signed } from "@/components/ui/format";
import { sampleEngine, SAMPLE_NOTE } from "@/tests/fixtures/sampleEngine";
import fieldFile from "@/tests/fixtures/data/field.json";
import playersFile from "@/tests/fixtures/data/players.json";
import teamsFile from "@/tests/fixtures/data/teams.json";
import type { FieldFile, FieldPoint, Player, PlayersFile, TeamsFile } from "@/lib/data/types";
import type { Outcome, Problem, Side } from "@/lib/results/types";

import { ButtonDemo, LoadStateDemo, MinutesDemo, PickerDemo, RetryDemo } from "./Demos";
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
  return players.find((player) => player.id === playerId)?.name ?? "Unknown player";
}

/** The two teams of the sample game, as the problem notes name them. */
function sideName(side: Side): string {
  return side === "home" || side === "a" ? "Kestrels" : "Lanterns";
}

/** A sample field of 570 team seasons, made up and seeded, for the full-size dot field. */
function sampleField(count: number): FieldPoint[] {
  let state = 7;
  const random = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  return Array.from({ length: count }, (_, i) => {
    const net = (random() + random() + random() - 1.5) * 14;
    return {
      season: `${1996 + (i % 29)}-${String((i % 29) + 97).slice(-2)}`,
      teamId: i % 30,
      abbr: "SMP",
      name: `Sample team ${i % 30}`,
      net,
      ortg: 110,
      drtg: 110,
    };
  });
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
  const shared = sharedNames(players);
  const pickerPlayers: PickerPlayer[] = players.map((player) => ({
    id: player.id,
    name: player.name,
    detail: playerDetail(player, shared.has(player.name)),
    ...(player.id === 101 ? { disabledReason: "already on this team" } : {}),
  }));
  const teamsOptions = teams.map((team) => ({
    id: team.id,
    city: team.city,
    name: team.name,
    abbr: team.abbr,
    ...(team.id === 3 ? { disabledReason: "not in this season" } : {}),
  }));
  const fullField = sampleField(570);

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
            <BigFigure
              label="This team, net rating per 100 possessions"
              estimate={teamAnswer.ratings.net}
              format={signed}
              size="hero"
            />
            <RangeTable
              caption="Players on the sample roster"
              columns={[
                { id: "name", label: "Player", rowHeader: true },
                { id: "pos", label: "Pos." },
                { id: "minutes", label: "Minutes", numeric: true },
              ]}
              rows={teamAnswer.players.map((entry) => {
                const player = players.find((p) => p.id === entry.playerId);
                const slot = roster.find((s) => s.playerId === entry.playerId);
                return {
                  key: String(entry.playerId),
                  cells: {
                    name: player?.name ?? "Unknown player",
                    pos: player?.pos ?? "none",
                    minutes: plain(slot?.minutes ?? 0),
                  },
                  range: entry.impact,
                  missingText: "no rating",
                };
              })}
              range={{ label: "Likely range per 100 possessions", domain: SCALE, format: signed, reference: 0 }}
            />
          </>
        )}
        <RangeTable
          caption="A long name and a double position"
          columns={[
            { id: "name", label: "Player", rowHeader: true },
            { id: "pos", label: "Pos." },
            { id: "minutes", label: "Minutes", numeric: true },
          ]}
          rows={[
            {
              key: "long",
              cells: { name: "Wolfeschlegelsteinhausenbergerdorff", pos: "C-F", minutes: "33.2" },
              range: { point: -21, lo: -127.5, hi: 114 },
            },
          ]}
          range={{ label: "Likely range per 100 possessions", domain: SCALE, format: signed, reference: 0 }}
        />
        <RangeTable
          caption="A sample line in another era"
          columns={[
            { id: "stat", label: "Stat", rowHeader: true },
            { id: "then", label: "Then", numeric: true },
            { id: "translated", label: "Translated", numeric: true },
          ]}
          rows={[
            {
              key: "points",
              cells: { stat: "Points", then: "30.1", translated: "34.2" },
              range: { point: 34, lo: 30, hi: 38 },
            },
            {
              key: "rebounds",
              cells: { stat: "Offensive rebounds", then: "not recorded", translated: "3.1" },
              missingText: "not recorded",
            },
            {
              key: "threes",
              cells: { stat: "Three-point percentage", then: "28.4%", translated: "33.0%" },
              range: { point: 33, lo: 27, hi: 39 },
            },
          ]}
          range={{ label: "Likely range per 36 minutes", domain: [0, 50], format: plain }}
        />
      </section>

      <section className={styles.section}>
        <h2>Team field</h2>
        {typeof teamAnswer === "object" && "kind" in teamAnswer ? null : (
          <>
            <TeamField seasons={field.seasons} estimate={teamAnswer.ratings.net} />
            <TeamField seasons={fullField} estimate={teamAnswer.ratings.net} />
          </>
        )}
      </section>

      <section className={styles.section}>
        <h2>Two figures side by side</h2>
        <div className={styles.pair}>
          <BigFigure
            label="Offence, points scored"
            estimate={{ point: 112.4, lo: 109.1, hi: 115.7 }}
            format={plain}
            size="side"
          />
          <BigFigure
            label="Defence, points allowed (fewer is better)"
            estimate={{ point: 108.2, lo: 104.9, hi: 111.5 }}
            format={plain}
            size="side"
          />
        </div>
      </section>

      <section className={styles.section}>
        <h2>Margin histogram</h2>
        <BigFigure
          label="Average margin, sample"
          estimate={{ point: 0.5, lo: 0, hi: 2 }}
          format={plain}
          size="side"
          rangeWords={(low, high) => `Between ${low} and ${high} from game to game luck in the simulation`}
        />
        {typeof simulated === "object" && "kind" in simulated ? null : (
          <MarginHistogram
            margins={simulated.margins}
            homeName="Kestrels"
            awayName="Lanterns"
            margin={simulated.margin}
            homeWins={simulated.homeWins}
          />
        )}
      </section>

      <section className={styles.section}>
        <h2>Before and after</h2>
        {typeof swap === "object" && "kind" in swap ? null : (
          <>
            <BeforeAfter
              label="Change in net per 100 possessions"
              before={swap.before.net}
              after={swap.after.net}
              domain={SCALE}
              format={signed}
              reference={0}
            />
            <BeforeAfter
              label="The second team, same change"
              before={swap.before.net}
              after={swap.after.net}
              domain={SCALE}
              format={signed}
              reference={0}
              tone="other"
            />
          </>
        )}
      </section>

      <section className={styles.section}>
        <h2>Pickers</h2>
        <PickerDemo players={pickerPlayers} teams={teamsOptions} seasons={SEASONS} />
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
          <li><ProblemNote problem={{ kind: "incomplete" }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "minutes_total", total: 236 }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "minutes_total", total: 236, side: "home" }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "minutes_total", total: Number.NaN }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "minutes_player", playerId: 103, minutes: 52 }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "minutes_player", playerId: 103, minutes: Number.NaN }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "too_few_players", count: 3 }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "too_few_players", count: 4, side: "away" }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "duplicate_player", playerId: 103 }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "unknown_player", playerId: 9999 }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "no_player_data", playerId: 103 }} nameOf={nameOf} sideName={sideName} /></li>
          <li><ProblemNote problem={{ kind: "did_not_play", playerId: 103, season: "1995-96" }} nameOf={nameOf} sideName={sideName} /></li>
        </ul>
      </section>

      <section className={styles.section}>
        <h2>Load states</h2>
        <LoadState state="loading" text="This can take a moment. Your choices are kept." minHeight={120} />
        <LoadState state="notConnected" text="The numbers are not connected yet." minHeight={120} />
        <LoadState state="empty" text="Pick a player or a team to see a result here." minHeight={120} />
        <RetryDemo />
        <h3>Changes while it stays on the page</h3>
        <LoadStateDemo />
      </section>

      <p className={styles.note}>{SAMPLE_NOTE}</p>
    </>
  );
}
