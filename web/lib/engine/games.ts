/**
 * The trade and simulator answers. Every check runs before any number is worked out: for a trade,
 * the moves (duplicates, then players who are not on the roster they leave), then the hand-set
 * minutes, then the two rosters after the trade, team a first. Nothing here is a formula of its
 * own.
 */
import type { DataLoaders } from "@/lib/data/load";
import { MAX_MINUTES } from "@/lib/data/load";
import type { League, Player, Slot, TeamsFile } from "@/lib/data/types";
import {
  checkNotAborted,
  incomplete,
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
import { simulateInWorker } from "@/lib/model/simulateClient";
import type {
  ChangeAnswer,
  Engine,
  Outcome,
  Problem,
  Side,
  TradeAnswer,
} from "@/lib/results/types";
import { type PairRosters, pairRosters } from "@/lib/state/pairRosters";
import { minutesAfterTrade } from "@/lib/state/tradeMinutes";
import type { TradeState } from "@/lib/state/url";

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
  return {
    tiers: meta.provenance.projection.tiers,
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
  if (a === null || b === null || (state.aOut.length === 0 && state.bOut.length === 0)) {
    return incomplete();
  }
  const inputs = await loadTradeInputs(data, signal);
  const pair = pairRosters(inputs.teams, inputs.players, a, b);
  const problem = movesProblem(state, pair);
  if (problem !== null) return { ok: false, problem };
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

/** The trade and simulator answers, over the data files the loaders give. */
export function createGamesEngine(
  data: DataLoaders,
  run: typeof simulateInWorker = simulateInWorker,
): Pick<Engine, "trade" | "simulate"> {
  void run;
  return {
    trade: (state: TradeState, signal: AbortSignal): Promise<Outcome<TradeAnswer>> =>
      trade(data, state, signal),
    simulate: () => Promise.reject(new Error("not implemented")),
  };
}
