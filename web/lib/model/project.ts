/**
 * Team projection: a team's ORtg, DRtg and net from its players' minutes, their RAPM draws and
 * the league means, plus a before-and-after change and a single player's impact.
 *
 * Port of `project_teams` and `app_golden._ratings`, `_change_ends` and `_player_ranges` in
 * src/simnba/projection.py and src/simnba/app_golden.py. Per draw b, with s_i = minutes_i / 48:
 *   ortg_b = level + home/2 + sum s_i o_ib - dBar_b
 *   drtg_b = level + home/2 + oBar_b - sum s_i d_ib
 *   net_b  = ortg_b - drtg_b
 * The point uses the point effects and the league's point means. Ratings exported here already
 * carry the learned shrink, so nothing is shrunk again.
 *
 * A range is the 2.5 and 97.5 points of the equal mixture over the draws, with the rating's
 * noise and learned miss as one sd. A change uses the same draw before and after, and its miss
 * scales with the square root of C, the squared movement of on-court share.
 */
import type { Draws } from "@/lib/data/load";
import { MAX_MINUTES, TEAM_MINUTES } from "@/lib/data/limits";
import type { League, Player, Slot } from "@/lib/data/types";
import { mixtureEnds } from "@/lib/model/mixture";
import type { Estimate, Problem, Ratings } from "@/lib/results/types";

/** The rating table: every known player (rated or not) and the draws of the rated ones. */
export interface RatingTable {
  readonly players: ReadonlyMap<number, Player>;
  readonly draws: Draws;
}

export type SlotsProblem = Extract<
  Problem,
  { kind: "minutes_total" | "minutes_player" | "too_few_players" | "duplicate_player" | "unknown_player" }
>;

type RatingName = keyof Ratings;
type RatingValues = Record<RatingName, number>;
type RatingDraws = Record<RatingName, Float64Array>;

interface Member {
  readonly id: number;
  /** On-court share of the team's possessions: minutes / 48. */
  readonly share: number;
  /** Column of the player in the draws; null when unrated, which counts as 0. */
  readonly column: number | null;
  readonly o: number;
  readonly d: number;
}

interface TeamDraws {
  readonly point: RatingValues;
  readonly draws: RatingDraws;
}

const RATINGS: readonly RatingName[] = ["ortg", "drtg", "net"];
const MINUTES_TOLERANCE = 0.05; // the page rounds to tenths; load.ts keeps its own, unexported, tolerance
const MIN_PLAYERS = 5;
const LOW_PERCENT = 2.5;
const HIGH_PERCENT = 97.5;

/** The value at index i. A missing entry means the inputs were not checked: refuse, never NaN. */
function valueAt<T>(values: ArrayLike<T>, index: number): T {
  const value = values[index];
  if (value === undefined) throw new RangeError(`index ${index} is outside its array`);
  return value;
}

function isFiniteNumber(value: number | null): value is number {
  return value !== null && Number.isFinite(value);
}

function finite(value: number, name: string): void {
  if (!Number.isFinite(value)) throw new RangeError(`${name} is not a finite number (${value})`);
}

function playerOf(table: RatingTable, playerId: number): Player {
  const player = table.players.get(playerId);
  if (player === undefined) throw new RangeError(`player ${playerId} is not in the rating table`);
  return player;
}

/** Refuses a table or a league whose ids, lengths or values do not fit together. */
function checkInputs(table: RatingTable, league: League): void {
  const { draws } = table;
  if (!Number.isInteger(draws.draws) || draws.draws < 1) {
    throw new RangeError(`the draw count must be a positive integer, got ${draws.draws}`);
  }
  if (draws.offence.length !== draws.defence.length) {
    throw new RangeError("offence and defence draws have different player counts");
  }
  for (const column of [...draws.offence, ...draws.defence]) {
    if (column.length !== draws.draws) throw new RangeError("a draw column has the wrong length");
  }
  for (const means of [league.oBarDraws, league.dBarDraws]) {
    if (means.length !== draws.draws) throw new RangeError("league draws do not match the draws");
  }
  for (const value of [league.level, league.home, league.oBar, league.dBar]) {
    finite(value, "league level, home or mean");
  }
  for (const sds of [league.noiseSd, league.missSd, league.changeMissSd]) {
    for (const r of RATINGS) {
      const sd = sds[r];
      finite(sd, `${r} sd`);
      if (sd < 0) throw new RangeError(`${r} sd must not be negative`);
    }
  }
  for (const player of table.players.values()) {
    if (player.draw === null) continue;
    if (!Number.isInteger(player.draw) || player.draw < 0 || player.draw >= draws.offence.length) {
      throw new RangeError(`player ${player.id} has a draw column outside the draws`);
    }
    if (!isFiniteNumber(player.o) || !isFiniteNumber(player.d)) {
      throw new RangeError(`rated player ${player.id} has no finite point effects`);
    }
  }
}

function problemText(problem: SlotsProblem): string {
  switch (problem.kind) {
    case "unknown_player":
      return `player ${problem.playerId} is not in the rating table`;
    case "duplicate_player":
      return `player ${problem.playerId} is listed twice`;
    case "minutes_player":
      return `player ${problem.playerId} has ${problem.minutes} minutes; each must be from 0 to 48`;
    case "too_few_players":
      return `${problem.count} players have minutes; at least ${MIN_PLAYERS} are needed`;
    case "minutes_total":
      return `the minutes total ${problem.total}, not ${TEAM_MINUTES}`;
  }
}

/**
 * The first problem with a list of slots, checked in this order: an unknown player, a player
 * listed twice, minutes that are not finite or are outside 0 to 48, fewer than five players with
 * minutes, and a total that is not 240 within 0.05. Null when the list is usable.
 */
export function slotsProblem(slots: readonly Slot[], table: RatingTable): SlotsProblem | null {
  for (const slot of slots) {
    if (!table.players.has(slot.playerId)) {
      return { kind: "unknown_player", playerId: slot.playerId };
    }
  }
  const seen = new Set<number>();
  for (const slot of slots) {
    if (seen.has(slot.playerId)) return { kind: "duplicate_player", playerId: slot.playerId };
    seen.add(slot.playerId);
  }
  for (const slot of slots) {
    const { minutes } = slot;
    if (!Number.isFinite(minutes) || minutes < 0 || minutes > MAX_MINUTES) {
      return { kind: "minutes_player", playerId: slot.playerId, minutes };
    }
  }
  const count = slots.filter((slot) => slot.minutes > 0).length;
  if (count < MIN_PLAYERS) return { kind: "too_few_players", count };
  const total = slots.reduce((sum, slot) => sum + slot.minutes, 0);
  if (Math.abs(total - TEAM_MINUTES) > MINUTES_TOLERANCE) return { kind: "minutes_total", total };
  return null;
}

/**
 * The members of a roster, sorted by player id. Sorting makes every sum below run in the same
 * order whatever order the slots came in, so the answers are identical, not just close.
 */
function membersOf(slots: readonly Slot[], table: RatingTable, league: League): Member[] {
  checkInputs(table, league);
  const problem = slotsProblem(slots, table);
  if (problem !== null) throw new RangeError(`projection: ${problemText(problem)}`);
  return slots
    .map((slot) => {
      const player = playerOf(table, slot.playerId);
      return {
        id: slot.playerId,
        share: slot.minutes / MAX_MINUTES,
        column: player.draw,
        // An unrated player adds nothing, whatever point values the table holds for him.
        o: player.draw === null ? 0 : (player.o ?? 0),
        d: player.draw === null ? 0 : (player.d ?? 0),
      };
    })
    .sort((a, b) => a.id - b.id);
}

/** sum_i share_i * side[column_i][b] for every draw b; unrated members add nothing. */
function sumByDraw(members: readonly Member[], side: readonly Float64Array[], count: number): Float64Array {
  const total = new Float64Array(count);
  for (const member of members) {
    if (member.column === null) continue;
    const column = valueAt(side, member.column);
    for (let b = 0; b < count; b++) {
      total[b] = valueAt(total, b) + member.share * valueAt(column, b);
    }
  }
  return total;
}

function pointSum(members: readonly Member[], side: "o" | "d"): number {
  return members.reduce((sum, member) => sum + member.share * member[side], 0);
}

/** Point and per-draw ratings of one roster, with the league means fixed per draw. */
function teamDraws(members: readonly Member[], table: RatingTable, league: League): TeamDraws {
  const count = table.draws.draws;
  const base = league.level + league.home / 2;
  const oTeam = sumByDraw(members, table.draws.offence, count);
  const dTeam = sumByDraw(members, table.draws.defence, count);
  const ortg = new Float64Array(count);
  const drtg = new Float64Array(count);
  const net = new Float64Array(count);
  for (let b = 0; b < count; b++) {
    ortg[b] = base + valueAt(oTeam, b) - valueAt(league.dBarDraws, b);
    drtg[b] = base + valueAt(league.oBarDraws, b) - valueAt(dTeam, b);
    net[b] = valueAt(ortg, b) - valueAt(drtg, b);
  }
  const oPoint = pointSum(members, "o");
  const dPoint = pointSum(members, "d");
  const ortgPoint = base + oPoint - league.dBar;
  const drtgPoint = base + league.oBar - dPoint;
  return {
    point: { ortg: ortgPoint, drtg: drtgPoint, net: ortgPoint - drtgPoint },
    draws: { ortg, drtg, net },
  };
}

/** Points 2.5 and 97.5 of a sorted list, by linear interpolation as numpy's default. */
function linearPercentile(sorted: Float64Array, percent: number): number {
  const position = ((sorted.length - 1) * percent) / 100;
  const below = Math.floor(position);
  const above = Math.min(below + 1, sorted.length - 1);
  const low = valueAt(sorted, below);
  return low + (position - below) * (valueAt(sorted, above) - low);
}

/** The plain 2.5 and 97.5 percentiles of the values: the limit of a mixture with no spread. */
function percentileEnds(values: Float64Array): { lo: number; hi: number } {
  if (!values.every(Number.isFinite)) throw new RangeError("a draw of the rating is not finite");
  const sorted = values.slice().sort();
  return {
    lo: linearPercentile(sorted, LOW_PERCENT),
    hi: linearPercentile(sorted, HIGH_PERCENT),
  };
}

/**
 * Ends of a spread of values. A positive sd gives the exact equal mixture; an sd of zero gives
 * the plain percentiles of the draws, the same limit a change with no miss takes.
 */
function spreadEnds(values: Float64Array, sd: number): { lo: number; hi: number } {
  return sd > 0 ? mixtureEnds(values, sd) : percentileEnds(values);
}

/** Ends of a change: exactly 0 when no share moved, else the mixture with miss * sqrt(C). */
function changeEnds(change: Float64Array, miss: number, moved: number): { lo: number; hi: number } {
  if (moved === 0) return { lo: 0, hi: 0 };
  if (miss === 0) return percentileEnds(change);
  return mixtureEnds(change, miss * Math.sqrt(moved));
}

function ratingSd(league: League, r: RatingName): number {
  return Math.hypot(league.noiseSd[r], league.missSd[r]);
}

/** C: the sum over every player on either side of the squared change in on-court share. */
function shareMoved(before: readonly Member[], after: readonly Member[]): number {
  const shareBefore = new Map(before.map((m) => [m.id, m.share]));
  const shareAfter = new Map(after.map((m) => [m.id, m.share]));
  const ids = [...new Set([...shareBefore.keys(), ...shareAfter.keys()])].sort((a, b) => a - b);
  return ids.reduce((sum, id) => {
    const moved = (shareAfter.get(id) ?? 0) - (shareBefore.get(id) ?? 0);
    return sum + moved * moved;
  }, 0);
}

/** A team's projected ORtg, DRtg and net, each with its range (2.5 and 97.5 points). */
export function projectTeam(slots: readonly Slot[], table: RatingTable, league: League): Ratings {
  const team = teamDraws(membersOf(slots, table, league), table, league);
  const range = (r: RatingName) => {
    const { lo, hi } = spreadEnds(team.draws[r], ratingSd(league, r));
    return { point: team.point[r], lo, hi };
  };
  return { net: range("net"), ortg: range("ortg"), drtg: range("drtg") };
}

/** After minus before, per rating, with the same draw on both sides and C from the share moves. */
export function changeBetween(
  before: readonly Slot[],
  after: readonly Slot[],
  table: RatingTable,
  league: League,
): Ratings {
  const beforeMembers = membersOf(before, table, league);
  const afterMembers = membersOf(after, table, league);
  const b = teamDraws(beforeMembers, table, league);
  const a = teamDraws(afterMembers, table, league);
  const moved = shareMoved(beforeMembers, afterMembers);
  const change = (r: RatingName): Estimate => {
    const diff = Float64Array.from(a.draws[r], (value, i) => value - valueAt(b.draws[r], i));
    const { lo, hi } = changeEnds(diff, league.changeMissSd[r], moved);
    return { point: a.point[r] - b.point[r], lo, hi };
  };
  return { net: change("net"), ortg: change("ortg"), drtg: change("drtg") };
}

/**
 * A player's own net impact against the mean of all rated players, not weighted by minutes: offence
 * plus defence, with C = 1 and the net change miss. Null when the player is unrated. An unknown id is
 * refused.
 */
export function playerImpact(playerId: number, table: RatingTable, league: League): Estimate | null {
  checkInputs(table, league);
  const player = playerOf(table, playerId);
  if (player.draw === null) return null;
  const column = player.draw;
  const net = Float64Array.from(
    valueAt(table.draws.offence, column),
    (value, b) => value + valueAt(valueAt(table.draws.defence, column), b),
  );
  const { lo, hi } = changeEnds(net, league.changeMissSd.net, 1);
  return { point: (player.o ?? 0) + (player.d ?? 0), lo, hi };
}

/** The ids, in the order given, of the players in the table who have no rating. */
export function unratedOf(ids: readonly number[], table: RatingTable): number[] {
  return ids.filter((id) => playerOf(table, id).draw === null);
}
