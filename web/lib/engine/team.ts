/**
 * The team and swap answers: a roster projected with the lib/model maths, and a one-for-one swap
 * with its change. Every check runs before any number is worked out: the roster checks of
 * slotsProblem first, then the swap's own (out on the roster, in known, in new). Nothing here is a
 * formula of its own.
 */
import type { DataLoaders } from "@/lib/data/load";
import type { League, Player, Slot } from "@/lib/data/types";
import { checkNotAborted, incomplete, ratingTableOf, untilAborted } from "@/lib/engine/shared";
import {
  type RatingTable,
  changeBetween,
  playerImpact,
  projectTeam,
  slotsProblem,
  unratedOf,
} from "@/lib/model/project";
import { usageOfFive } from "@/lib/model/usage";
import type { ChangeAnswer, Engine, Outcome, Problem, TeamAnswer } from "@/lib/results/types";
import { replaceSlots } from "@/lib/state/minutes";
import type { SwapState, TeamState } from "@/lib/state/url";

/** The players on the floor at once. */
const FIVE = 5;

/** What a projection needs, loaded together. */
interface Inputs {
  readonly tiers: TeamAnswer["tiers"];
  readonly table: RatingTable;
  readonly league: League;
}

/**
 * The files a projection needs. A failed file rejects the question; an abort ends the wait at once
 * and nothing is worked out after it.
 */
async function loadInputs(data: DataLoaders, signal: AbortSignal): Promise<Inputs> {
  const [meta, players, league, draws] = await untilAborted(
    Promise.all([data.loadMeta(), data.loadPlayers(), data.loadLeague(), data.loadDraws()]),
    signal,
  );
  checkNotAborted(signal);
  return {
    tiers: meta.provenance.projection.tiers,
    table: ratingTableOf(players.players, draws),
    league,
  };
}

/** No team chosen and no roster: the page has nothing to ask yet. */
function unchosen(side: { readonly team: number | null; readonly slots: readonly Slot[] }): boolean {
  return side.team === null && side.slots.length === 0;
}

/**
 * Usage of the five on the floor, when they are five different players who are all on the roster.
 * Null when one has no usage on file, and when the five have no usage at all: usageOfFive refuses
 * a total of 0, so the total is checked first and nothing is caught.
 */
function fiveUsageOf(
  floor: readonly number[],
  slots: readonly Slot[],
  inputs: Inputs,
): TeamAnswer["fiveUsage"] {
  const onRoster = (id: number): boolean => slots.some((slot) => slot.playerId === id);
  if (floor.length !== FIVE || new Set(floor).size !== FIVE || !floor.every(onRoster)) return null;
  const five = floor.map((id) => knownPlayer(inputs.table, id));
  const total = five.reduce((sum, player) => sum + (player.usg ?? 0), 0);
  if (!(total > 0)) return null;
  return usageOfFive(
    inputs.league.usage,
    five.map((player) => ({ usg: player.usg, shot: player.shot })),
  );
}

/** A player the roster check has already passed: he must be in the table. */
function knownPlayer(table: RatingTable, id: number): Player {
  const player = table.players.get(id);
  if (player === undefined) throw new RangeError(`player ${id} is not in the rating table`);
  return player;
}

function teamAnswer(state: TeamState, inputs: Inputs): TeamAnswer {
  const { table, league } = inputs;
  return {
    tiers: inputs.tiers,
    ratings: projectTeam(state.slots, table, league),
    players: state.slots.map((slot) => ({
      playerId: slot.playerId,
      impact: playerImpact(slot.playerId, table, league),
    })),
    fiveUsage: fiveUsageOf(state.floor, state.slots, inputs),
  };
}

/**
 * The first problem with a swap: the roster, then `out` on it, then `incoming` known, then
 * `incoming` new to the team.
 */
function swapProblem(
  slots: readonly Slot[],
  out: number,
  incoming: number,
  table: RatingTable,
): Problem | null {
  const roster = slotsProblem(slots, table);
  if (roster !== null) return roster;
  if (!slots.some((slot) => slot.playerId === out)) return { kind: "unknown_player", playerId: out };
  if (!table.players.has(incoming)) return { kind: "unknown_player", playerId: incoming };
  if (slots.some((slot) => slot.playerId === incoming)) {
    return { kind: "duplicate_player", playerId: incoming };
  }
  return null;
}

/**
 * Players with minutes in either roster, once each: the before roster's players in its order, then
 * the players who join, so the incoming player comes last.
 */
function unratedCandidates(before: readonly Slot[], after: readonly Slot[]): number[] {
  const minutesBefore = new Map(before.map((slot) => [slot.playerId, slot.minutes]));
  const minutesAfter = new Map(after.map((slot) => [slot.playerId, slot.minutes]));
  const joining = after.map((slot) => slot.playerId).filter((id) => !minutesBefore.has(id));
  const ids = [...before.map((slot) => slot.playerId), ...joining];
  return ids.filter((id) => (minutesBefore.get(id) ?? 0) > 0 || (minutesAfter.get(id) ?? 0) > 0);
}

function changeAnswer(before: readonly Slot[], after: readonly Slot[], inputs: Inputs): ChangeAnswer {
  const { table, league } = inputs;
  return {
    tiers: inputs.tiers,
    unrated: unratedOf(unratedCandidates(before, after), table),
    before: projectTeam(before, table, league),
    after: projectTeam(after, table, league),
    change: changeBetween(before, after, table, league),
  };
}

/** The team and swap answers, over the data files the loaders give. */
export function createTeamEngine(data: DataLoaders): Pick<Engine, "team" | "swap"> {
  return {
    team: async (state: TeamState, signal: AbortSignal): Promise<Outcome<TeamAnswer>> => {
      checkNotAborted(signal);
      if (unchosen(state)) return incomplete();
      const inputs = await loadInputs(data, signal);
      const problem = slotsProblem(state.slots, inputs.table);
      if (problem !== null) return { ok: false, problem };
      return { ok: true, value: teamAnswer(state, inputs) };
    },
    swap: async (state: SwapState, signal: AbortSignal): Promise<Outcome<ChangeAnswer>> => {
      checkNotAborted(signal);
      const out = state.out;
      const joining = state.in;
      if (unchosen(state) || out === null || joining === null) return incomplete();
      const inputs = await loadInputs(data, signal);
      const problem = swapProblem(state.slots, out, joining, inputs.table);
      if (problem !== null) return { ok: false, problem };
      const after = replaceSlots(state.slots, [out], [joining]).slots;
      return { ok: true, value: changeAnswer(state.slots, after, inputs) };
    },
  };
}
