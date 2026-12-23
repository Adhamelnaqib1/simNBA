/**
 * The rosters of two teams for one trade or simulation. A player who played for both teams in the
 * latest season stands only with the team he played for last (`Player.teams`, latest last). He
 * leaves the other roster, and that roster's other players take his minutes (see `removeSlot`).
 */
import type { Player, Slot, TeamsFile } from "@/lib/data/types";
import { removeSlot } from "@/lib/state/minutes";

/** A player on both rosters, and the team that keeps him. */
export interface SharedPlayer {
  readonly playerId: number;
  readonly keptBy: number;
}

export interface PairRosters {
  readonly first: Slot[];
  readonly second: Slot[];
  /** In the roster order of `first`. */
  readonly shared: SharedPlayer[];
}

/**
 * Both rosters of the pair `first` and `second`, with each shared player on one of them only.
 * A roster with nobody to drop is returned as it is in `teams.json`, the same object.
 * Throws a RangeError when a shared player is missing from `players` or his teams do not include
 * both teams: that is a broken export, not something to guess at.
 */
export function pairRosters(
  teams: TeamsFile,
  players: readonly Player[],
  first: number,
  second: number,
): PairRosters {
  const firstRoster = rosterOf(teams, first);
  const secondRoster = rosterOf(teams, second);
  const byId = new Map(players.map((p) => [p.id, p]));
  const onSecond = new Set(secondRoster.map((s) => s.playerId));

  const shared: SharedPlayer[] = [];
  for (const slot of firstRoster) {
    if (!onSecond.has(slot.playerId)) continue;
    shared.push({
      playerId: slot.playerId,
      keptBy: keeperOf(byId, slot.playerId, first, second),
    });
  }

  return {
    first: dropped(firstRoster, shared, first),
    second: dropped(secondRoster, shared, second),
    shared,
  };
}

function rosterOf(teams: TeamsFile, teamId: number): Slot[] {
  return teams.teams.find((t) => t.id === teamId)?.roster ?? [];
}

/** The team of the pair that the player played for last. */
function keeperOf(
  byId: ReadonlyMap<number, Player>,
  playerId: number,
  first: number,
  second: number,
): number {
  const teams = byId.get(playerId)?.teams ?? [];
  const inFirst = teams.lastIndexOf(first);
  const inSecond = teams.lastIndexOf(second);
  if (inFirst < 0 || inSecond < 0) {
    throw new RangeError(
      `Player ${playerId} is on the rosters of teams ${first} and ${second}, but his teams are [${teams.join(", ")}].`,
    );
  }
  return inFirst > inSecond ? first : second;
}

/** The roster of `teamId` without the shared players this team does not keep, in roster order. */
function dropped(
  roster: Slot[],
  shared: readonly SharedPlayer[],
  teamId: number,
): Slot[] {
  const gone = new Set(
    shared.filter((s) => s.keptBy !== teamId).map((s) => s.playerId),
  );
  if (gone.size === 0) return roster;
  let slots = roster;
  for (const slot of roster) {
    if (gone.has(slot.playerId)) slots = removeSlot(slots, slot.playerId).slots;
  }
  return slots;
}
