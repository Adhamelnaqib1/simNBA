/**
 * The season answer: a team built from one season, played through the schedule of another season
 * against that season's other teams. The built team takes the place of the team it replaces: its
 * row, conference and record are the replaced team's, and its games are the replaced team's games.
 * Every other team plays with its own roster in the season being played. The model itself is in
 * lib/model/season.ts; this file only builds its input from the files and summarises its output.
 */
import { MAX_MINUTES } from "@/lib/data/limits";
import type { DataLoaders, Draws } from "@/lib/data/load";
import type { Meta, SeasonFile, SeasonIndex, SeasonTeam, Slot } from "@/lib/data/types";
import { exactTotalProblem } from "@/lib/engine/games";
import { checkNotAborted, incomplete, ratingTableOf, untilAborted } from "@/lib/engine/shared";
import { type RatingTable, slotsProblem, unratedOf } from "@/lib/model/project";
import type { SeasonInput, SeasonOutput } from "@/lib/model/season";
import { seasonInWorker } from "@/lib/model/seasonClient";
import { percentile } from "@/lib/model/simulate";
import type { Engine, Estimate, Outcome, SeasonAnswer } from "@/lib/results/types";
import type { SeasonState } from "@/lib/state/url";

/** Runs one season input: the worker in the site, the model itself in tests. */
export type SeasonRun = (input: SeasonInput, signal: AbortSignal) => Promise<SeasonOutput>;

/** The 2.5 and 97.5 percentiles that bound a team's wins. */
const LOW_PERCENT = 2.5;
const HIGH_PERCENT = 97.5;
/** The places that make the playoffs in one conference. */
const PLAYOFF_PLACES = 8;

/** What a season answer needs, loaded together. */
interface SeasonInputs {
  readonly meta: Meta;
  readonly table: RatingTable;
  readonly draws: Draws;
  readonly index: SeasonIndex;
  /** The season to play: its schedule, and every other team. */
  readonly played: SeasonFile;
  /** The season the built team is from: its pace. */
  readonly built: SeasonFile;
}

/** The files a season answer needs. A failed file rejects the question; an abort ends the wait at once. */
async function loadSeasonInputs(
  data: DataLoaders,
  from: string,
  playing: string,
  signal: AbortSignal,
): Promise<SeasonInputs> {
  const [meta, players, draws, index, played, built] = await untilAborted(
    Promise.all([
      data.loadMeta(),
      data.loadPlayers(),
      data.loadDraws(),
      data.loadSeasonIndex(),
      data.loadSeason(playing),
      data.loadSeason(from),
    ]),
    signal,
  );
  checkNotAborted(signal);
  return { meta, table: ratingTableOf(players.players, draws), draws, index, played, built };
}

/** The team with this id in a season file, and its position there. Refused by name when absent. */
function teamIn(file: SeasonFile, id: number, role: string): { team: SeasonTeam; position: number } {
  const position = file.teams.findIndex((entry) => entry.id === id);
  const team = file.teams[position];
  if (team === undefined) throw new Error(`${role} team ${id} is not in the ${file.season} season file`);
  return { team, position };
}

/**
 * The net rating of a roster in every rating draw: the sum over its players of minutes over 48 times
 * offence plus defence. An unrated player counts as 0. The league means cancel in every difference
 * the model takes, so they are left out.
 */
function netDraws(slots: readonly Slot[], table: RatingTable): Float64Array {
  const { draws } = table;
  const net = new Float64Array(draws.draws);
  for (const slot of slots) {
    const player = table.players.get(slot.playerId);
    if (player === undefined) throw new Error(`player ${slot.playerId} is not in players.json`);
    if (player.draw === null) continue;
    const offence = draws.offence[player.draw];
    const defence = draws.defence[player.draw];
    if (offence === undefined || defence === undefined) {
      throw new RangeError(`player ${slot.playerId} has a draw column outside the draws`);
    }
    const share = slot.minutes / MAX_MINUTES;
    for (let b = 0; b < draws.draws; b += 1) {
      net[b] = (net[b] ?? 0) + share * ((offence[b] ?? 0) + (defence[b] ?? 0));
    }
  }
  return net;
}

/** The rows of every team, one per draw, flattened as the model reads them: draw b, team t at b * teams + t. */
function flatNet(rows: readonly Float64Array[], draws: number): Float64Array {
  const teams = rows.length;
  const net = new Float64Array(draws * teams);
  rows.forEach((row, t) => {
    for (let b = 0; b < draws; b += 1) net[b * teams + t] = row[b] ?? 0;
  });
  return net;
}

/** The model's input: the replaced team's row is the built roster, its pace and its games. */
function inputOf(
  inputs: SeasonInputs,
  built: SeasonTeam,
  replacedAt: number,
  slots: readonly Slot[],
  seed: number,
): SeasonInput {
  const { played, index, table } = inputs;
  const rows = played.teams.map((team, t) => netDraws(t === replacedAt ? slots : team.roster, table));
  return {
    net: flatNet(rows, table.draws.draws),
    teams: played.teams.length,
    missSd: index.model.missSd,
    pace: Float64Array.from(played.teams, (team, t) => (t === replacedAt ? built.pace : team.pace)),
    schedule: Int32Array.from(played.games.flat()),
    hca: index.model.hca,
    sigma: index.model.sigma,
    sims: index.model.sims,
    seed,
    conf: Uint8Array.from(played.teams, (team) => (team.conf === "East" ? 0 : 1)),
    watch: replacedAt,
  };
}

/** The wins of one team over the simulated seasons, as a list. */
function winsOf(wins: Int32Array, teams: number, team: number): number[] {
  const seasons = wins.length / teams;
  const values: number[] = [];
  for (let s = 0; s < seasons; s += 1) values.push(wins[s * teams + team] ?? 0);
  return values;
}

function mean(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** The mean and the 2.5 and 97.5 percentiles of a list of wins, by numpy's linear rule. */
function estimateOf(values: readonly number[]): Estimate {
  const sorted = [...values].sort((a, b) => a - b);
  return {
    point: mean(values),
    lo: percentile(sorted, LOW_PERCENT),
    hi: percentile(sorted, HIGH_PERCENT),
  };
}

/** The answer from the model's output and the season the built team plays. */
function summarise(
  output: SeasonOutput,
  inputs: SeasonInputs,
  state: { team: number; seed: number; slots: readonly Slot[] },
  replacedAt: number,
): SeasonAnswer {
  const { played, table, index } = inputs;
  const teams = played.teams.length;
  const places = Array.from(output.place);
  const counts = new Map<number, number>();
  for (const won of winsOf(output.wins, teams, replacedAt)) counts.set(won, (counts.get(won) ?? 0) + 1);
  const own = estimateOf(winsOf(output.wins, teams, replacedAt));
  return {
    tiers: inputs.meta.provenance.simulator.tiers,
    wins: own,
    games: played.games.filter(([home, away]) => home === replacedAt || away === replacedAt).length,
    winCounts: [...counts].sort(([a], [b]) => a - b).map(([wins, seasons]) => ({ wins, seasons })),
    place: {
      average: mean(places),
      first: places.filter((place) => place === 1).length / places.length,
      topEight: places.filter((place) => place <= PLAYOFF_PLACES).length / places.length,
    },
    table: played.teams.map((team, t) => ({
      teamId: t === replacedAt ? state.team : team.id,
      conf: team.conf,
      wins: estimateOf(winsOf(output.wins, teams, t)),
      record: team.record,
      built: t === replacedAt,
    })),
    seasons: index.model.sims,
    seed: state.seed,
    unrated: unratedOf(
      state.slots.filter((slot) => slot.minutes > 0).map((slot) => slot.playerId),
      table,
    ),
  };
}

/**
 * The season answer. Its inputs are checked first: a missing choice is incomplete; the built roster
 * must pass the simulator's roster rules; a team that is not in its season file is refused by name.
 */
async function season(
  data: DataLoaders,
  run: SeasonRun,
  state: SeasonState,
  signal: AbortSignal,
): Promise<Outcome<SeasonAnswer>> {
  checkNotAborted(signal);
  const { team, season: from, in: playing, replaces, slots, seed } = state;
  if (team === null || from === null || playing === null || replaces === null) return incomplete();
  const inputs = await loadSeasonInputs(data, from, playing, signal);
  const built = teamIn(inputs.built, team, "built");
  const replacedAt = teamIn(inputs.played, replaces, "replaced").position;
  const problem = slotsProblem(slots, inputs.table) ?? exactTotalProblem(slots);
  if (problem !== null) return { ok: false, problem };
  const input = inputOf(inputs, built.team, replacedAt, slots, seed);
  const output = await untilAborted(run(input, signal), signal);
  return { ok: true, value: summarise(output, inputs, { team, seed, slots }, replacedAt) };
}

/** The season answer over the data loaders. The run defaults to the worker. */
export function createSeasonEngine(
  data: DataLoaders,
  run: SeasonRun = seasonInWorker,
): Pick<Engine, "season"> {
  return {
    season: (state: SeasonState, signal: AbortSignal): Promise<Outcome<SeasonAnswer>> =>
      season(data, run, state, signal),
  };
}
