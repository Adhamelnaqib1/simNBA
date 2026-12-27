/**
 * The trade and simulator answers. Every check runs before any number is worked out: for a trade,
 * the moves (duplicates, then players who are not on the roster they leave), then the hand-set
 * minutes, then the two rosters after the trade, team a first. Nothing here is a formula of its
 * own.
 */
import { type DataLoaders, type Draws, MAX_MINUTES, TEAM_MINUTES } from "@/lib/data/load";
import type {
  League,
  Player,
  SeasonFile,
  SimFile,
  Slot,
  Team,
  TeamsFile,
  UnitsFile,
} from "@/lib/data/types";
import {
  checkNotAborted,
  incomplete,
  projectionTiers,
  ratingTableOf,
  unratedCandidates,
  untilAborted,
} from "@/lib/engine/shared";
import {
  type RatingTable,
  changeBetween,
  projectTeam,
  slotsProblem,
  unratedOf,
} from "@/lib/model/project";
import type { SimInput, SimSide } from "@/lib/model/simulate";
import { type SimOutput, simulateInWorker } from "@/lib/model/simulateClient";
import type {
  ChangeAnswer,
  Engine,
  Outcome,
  Problem,
  SimAnswer,
  Side,
  TradeAnswer,
} from "@/lib/results/types";
import { type PairRosters, pairRosters } from "@/lib/state/pairRosters";
import { minutesAfterTrade } from "@/lib/state/tradeMinutes";
import type { SideState, SimState, TradeState } from "@/lib/state/url";

/** Minutes of two rosters count as the same when they differ by less than half a tenth. */
const SAME_MINUTES = 0.05;

/** What a trade needs, loaded together. */
interface TradeInputs {
  readonly tiers: ChangeAnswer["tiers"];
  readonly table: RatingTable;
  readonly league: League;
  readonly teams: TeamsFile;
  readonly players: readonly Player[];
}

/** The files a trade needs. A failed file rejects the question; an abort ends the wait at once. */
async function loadTradeInputs(data: DataLoaders, signal: AbortSignal): Promise<TradeInputs> {
  const [meta, players, teams, league, draws] = await untilAborted(
    Promise.all([
      data.loadMeta(),
      data.loadPlayers(),
      data.loadTeams(),
      data.loadLeague(),
      data.loadDraws(),
    ]),
    signal,
  );
  checkNotAborted(signal);
  // A trade is on the rosters of teams.json's season, the newest one, so its tiers name box scores.
  return {
    tiers: projectionTiers(meta.provenance.projection.tiers, teams.season, teams.season),
    table: ratingTableOf(players.players, draws),
    league,
    teams,
    players: players.players,
  };
}

/** The first player listed twice, in the order the lists are read. */
function firstDuplicate(ids: readonly number[]): number | null {
  const seen = new Set<number>();
  for (const id of ids) {
    if (seen.has(id)) return id;
    seen.add(id);
  }
  return null;
}

/** The first player of `ids` who is not on the roster of the team he leaves. */
function firstUnknownLeaver(ids: readonly number[], roster: readonly Slot[]): number | null {
  return ids.find((id) => !roster.some((slot) => slot.playerId === id)) ?? null;
}

/**
 * The side a player is on after the trade: team a keeps its players who do not leave and takes
 * team b's leavers; team b does the same. Null when he is on neither roster after it.
 */
function sideAfterTrade(id: number, state: TradeState, pair: PairRosters): Side | null {
  const onFirst = pair.first.some((slot) => slot.playerId === id);
  const onSecond = pair.second.some((slot) => slot.playerId === id);
  if ((onFirst && !state.aOut.includes(id)) || state.bOut.includes(id)) return "a";
  if ((onSecond && !state.bOut.includes(id)) || state.aOut.includes(id)) return "b";
  return null;
}

/**
 * The first problem with the moves and the hand-set minutes: a player listed twice, a player not
 * on the roster he leaves, then a minute outside 0 to 48. A player who ends on neither side has no
 * side in the problem; a minute for him inside the range is ignored, as minutesAfterTrade does.
 */
function movesProblem(state: TradeState, pair: PairRosters): Problem | null {
  const duplicate = firstDuplicate([...state.aOut, ...state.bOut]);
  if (duplicate !== null) return { kind: "duplicate_player", playerId: duplicate };
  const leaverA = firstUnknownLeaver(state.aOut, pair.first);
  if (leaverA !== null) return { kind: "unknown_player", playerId: leaverA };
  const leaverB = firstUnknownLeaver(state.bOut, pair.second);
  if (leaverB !== null) return { kind: "unknown_player", playerId: leaverB };
  for (const { playerId, minutes } of state.minutes) {
    if (minutes >= 0 && minutes <= MAX_MINUTES) continue;
    const side = sideAfterTrade(playerId, state, pair);
    return side === null
      ? { kind: "minutes_player", playerId, minutes }
      : { kind: "minutes_player", playerId, minutes, side };
  }
  return null;
}

/**
 * The first problem with a team's roster after the trade, named with its side. A duplicate or an
 * unknown player has no side in the Problem type; both are impossible after the moves are checked.
 */
function rosterProblem(slots: readonly Slot[], side: Side, table: RatingTable): Problem | null {
  const problem = slotsProblem(slots, table);
  if (problem === null) return null;
  if (problem.kind === "duplicate_player" || problem.kind === "unknown_player") return problem;
  return { ...problem, side };
}

/** The simulator's share check needs a total of exactly the team's minutes, so a total off by more is named here. */
const EXACT_TOTAL = 1e-8;

/**
 * A roster whose minutes total is not exactly the team's, as a problem; null when it is. Shared
 * by every season the simulator plays, so the season simulator refuses the same rosters.
 */
export function exactTotalProblem(slots: readonly Slot[]): { kind: "minutes_total"; total: number } | null {
  const total = slots.reduce((sum, slot) => sum + slot.minutes, 0);
  return Math.abs(total - TEAM_MINUTES) > EXACT_TOTAL ? { kind: "minutes_total", total } : null;
}

/** A side's roster as the simulator takes it: the roster checks, then the exact total. */
function simRosterProblem(slots: readonly Slot[], side: Side, table: RatingTable): Problem | null {
  const problem = rosterProblem(slots, side, table);
  if (problem !== null) return problem;
  const total = exactTotalProblem(slots);
  return total === null ? null : { ...total, side };
}

/** One team's change: its roster before and after the trade, and what it projects to. */
function sideAnswer(
  before: readonly Slot[],
  after: readonly Slot[],
  inputs: TradeInputs,
): ChangeAnswer {
  const { table, league } = inputs;
  return {
    tiers: inputs.tiers,
    unrated: unratedOf(unratedCandidates(before, after), table),
    before: projectTeam(before, table, league),
    after: projectTeam(after, table, league),
    change: changeBetween(before, after, table, league),
  };
}

/** The trade answer: the moves are checked, then the two rosters after the trade. */
async function trade(
  data: DataLoaders,
  state: TradeState,
  signal: AbortSignal,
): Promise<Outcome<TradeAnswer>> {
  checkNotAborted(signal);
  const { a, b } = state;
  // A team against itself has no trade to work out, and the same team is no two sides.
  if (a === null || b === null || a === b || (state.aOut.length === 0 && state.bOut.length === 0)) {
    return incomplete();
  }
  const inputs = await loadTradeInputs(data, signal);
  const pair = pairRosters(inputs.teams, inputs.players, a, b);
  const problem = movesProblem(state, pair);
  if (problem !== null) return { ok: false, problem };
  // The rosters before the trade are checked too, so an unknown team never reaches the maths.
  const before = rosterProblem(pair.first, "a", inputs.table) ??
    rosterProblem(pair.second, "b", inputs.table);
  if (before !== null) return { ok: false, problem: before };
  const afterA = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "a");
  const afterB = minutesAfterTrade({ a: pair.first, b: pair.second }, state, "b");
  const rosters =
    rosterProblem(afterA, "a", inputs.table) ?? rosterProblem(afterB, "b", inputs.table);
  if (rosters !== null) return { ok: false, problem: rosters };
  return {
    ok: true,
    value: {
      a: sideAnswer(pair.first, afterA, inputs),
      b: sideAnswer(pair.second, afterB, inputs),
    },
  };
}

/** What a simulation needs, loaded together. */
interface SimInputs {
  readonly tiers: SimAnswer["tiers"];
  readonly table: RatingTable;
  readonly players: readonly Player[];
  /** teams.json: the newest season, which a side with no season plays. */
  readonly teams: TeamsFile;
  /** The season files of the seasons the two sides name, by season. */
  readonly seasons: ReadonlyMap<string, SeasonFile>;
  readonly league: League;
  readonly sim: SimFile;
  readonly units: UnitsFile;
  readonly draws: Draws;
}

/** The distinct seasons the two sides name, in the order they are named. */
function seasonsNamed(state: SimState): string[] {
  const named = [state.home.season, state.away.season].filter((s): s is string => s !== null);
  return [...new Set(named)];
}

/** The files a simulation needs. A failed file rejects the question; an abort ends the wait at once. */
async function loadSimInputs(
  data: DataLoaders,
  state: SimState,
  signal: AbortSignal,
): Promise<SimInputs> {
  const [meta, players, teams, league, sim, units, draws, files] = await untilAborted(
    Promise.all([
      data.loadMeta(),
      data.loadPlayers(),
      data.loadTeams(),
      data.loadLeague(),
      data.loadSim(),
      data.loadUnits(),
      data.loadDraws(),
      Promise.all(seasonsNamed(state).map((season) => data.loadSeason(season))),
    ]),
    signal,
  );
  checkNotAborted(signal);
  return {
    tiers: meta.provenance.simulator.tiers,
    table: ratingTableOf(players.players, draws),
    players: players.players,
    teams,
    seasons: new Map(files.map((file) => [file.season, file])),
    league,
    sim,
    units,
    draws,
  };
}

/**
 * The first problem with the simulator's two rosters: home's roster, then away's. A player on both
 * sides is allowed: each side plays him with its own minutes.
 */
function simulatorProblem(state: SimState, table: RatingTable): Problem | null {
  return (
    simRosterProblem(state.home.slots, "home", table) ??
    simRosterProblem(state.away.slots, "away", table)
  );
}

/** Whether a roster's minutes are the team's own list, to the tenth. */
function sameMinutes(slots: readonly Slot[], roster: readonly Slot[]): boolean {
  return (
    slots.length === roster.length &&
    slots.every((slot) => {
      const listed = roster.find((entry) => entry.playerId === slot.playerId);
      return listed !== undefined && Math.abs(listed.minutes - slot.minutes) < SAME_MINUTES;
    })
  );
}

/** The season a side plays: its own, or the newest, which is teams.json, when it names none. */
function seasonOf(side: SideState, inputs: SimInputs): string {
  return side.season ?? inputs.teams.season;
}

/** The teams of a side's season: its season file, or teams.json for a side with no season. */
function teamsOf(side: SideState, inputs: SimInputs): readonly Team[] {
  if (side.season === null) return inputs.teams.teams;
  return inputs.seasons.get(side.season)?.teams ?? [];
}

/**
 * One side of the simulator. Its team and pace are the team of its own season; a side with no
 * base team, or a team id that is not in that season, has the league's pace. Its real units are
 * used only when its season is the units season and its minutes are the team's own, otherwise the
 * simulator samples the fives from the minutes.
 */
function simSide(side: SideState, inputs: SimInputs): SimSide {
  const team = teamsOf(side, inputs).find((entry) => entry.id === side.team);
  return {
    slots: side.slots,
    pace: team?.pace ?? inputs.league.pace,
    units:
      team === undefined ? null : unitsFor(team, seasonOf(side, inputs), side.slots, inputs.units),
  };
}

/** The team's real units, when its season is the units season, its roster is unedited and units.json has the team. */
function unitsFor(
  team: Team,
  season: string,
  slots: readonly Slot[],
  units: UnitsFile,
): SimSide["units"] {
  if (season !== units.season || !sameMinutes(slots, team.roster)) return null;
  const entry = units.teams.find((unit) => unit.teamId === team.id);
  return entry === undefined ? null : { o: entry.o, d: entry.d, players: entry.players };
}

/** Each rated player's column in the draws. An unrated player has none, and counts as 0. */
function columnsOf(players: readonly Player[]): Map<number, number> {
  const columns = new Map<number, number>();
  for (const player of players) {
    if (player.draw !== null) columns.set(player.id, player.draw);
  }
  return columns;
}

/** Usage and shot share of every player, by id. */
function usageOf(players: readonly Player[]): SimInput["usage"] {
  return new Map(players.map((player) => [player.id, { usg: player.usg, shot: player.shot }]));
}

/** The simulator's input for a checked state. */
function simInputOf(state: SimState, inputs: SimInputs): SimInput {
  return {
    home: simSide(state.home, inputs),
    away: simSide(state.away, inputs),
    ratings: {
      o: inputs.draws.offence,
      d: inputs.draws.defence,
      column: columnsOf(inputs.players),
    },
    league: { level: inputs.league.level, home: inputs.league.home },
    sim: inputs.sim,
    usage: usageOf(inputs.players),
    curve: inputs.league.usage,
    seed: state.seed,
  };
}

/** The players with minutes on either side who have no rating, home side first. */
function unratedSides(state: SimState, table: RatingTable): number[] {
  const playing = (slots: readonly Slot[]): number[] =>
    slots.filter((slot) => slot.minutes > 0).map((slot) => slot.playerId);
  return unratedOf([...playing(state.home.slots), ...playing(state.away.slots)], table);
}

/** A side with no team and no players: the page has nothing to ask yet. */
function unchosenSide(side: SideState): boolean {
  return side.team === null && side.slots.length === 0;
}

/** The simulator answer: its input is checked first, then the run gives the numbers. */
async function simulate(
  data: DataLoaders,
  run: typeof simulateInWorker,
  state: SimState,
  signal: AbortSignal,
): Promise<Outcome<SimAnswer>> {
  checkNotAborted(signal);
  if (unchosenSide(state.home) || unchosenSide(state.away)) return incomplete();
  const inputs = await loadSimInputs(data, state, signal);
  const problem = simulatorProblem(state, inputs.table);
  if (problem !== null) return { ok: false, problem };
  const output: SimOutput = await untilAborted(run(simInputOf(state, inputs), signal), signal);
  return {
    ok: true,
    value: { ...output, tiers: inputs.tiers, unrated: unratedSides(state, inputs.table) },
  };
}

/** The trade and simulator answers, over the data files the loaders give. */
export function createGamesEngine(
  data: DataLoaders,
  run: typeof simulateInWorker = simulateInWorker,
): Pick<Engine, "trade" | "simulate"> {
  return {
    trade: (state: TradeState, signal: AbortSignal): Promise<Outcome<TradeAnswer>> =>
      trade(data, state, signal),
    simulate: (state: SimState, signal: AbortSignal): Promise<Outcome<SimAnswer>> =>
      simulate(data, run, state, signal),
  };
}
