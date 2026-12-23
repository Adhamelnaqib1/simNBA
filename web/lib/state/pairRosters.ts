/**
 * The rosters of two teams for one trade or simulation. A player who played for both teams in the
 * latest season stands only with the later of the two (`Player.teams`, latest last). The player
 * leaves the other roster, whose other players take the minutes (see `removeSlot`).
 */
import type { Player, Slot, TeamsFile } from "@/lib/data/types";
import { removeSlot } from "@/lib/state/minutes";

/** A player on both rosters, and the team that keeps the player. */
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
 * Throws a RangeError when a shared player is missing from `players` or has teams that do not
 * include both: that is a broken export, not something to guess at.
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
    first: dropShared(firstRoster, shared, first),
    second: dropShared(secondRoster, shared, second),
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
      `Player ${playerId} is on the rosters of teams ${first} and ${second}, but the player's teams are [${teams.join(", ")}].`,
    );
  }
  return inFirst > inSecond ? first : second;
}

/**
 * One team's slots without the shared players the other team keeps. The rest take the minutes, so
 * the team keeps its total. With nobody to drop, the slots come back as the same object.
 */
export function dropShared(
  slots: Slot[],
  shared: readonly SharedPlayer[],
  teamId: number,
): Slot[] {
  const gone = new Set(
    shared.filter((s) => s.keptBy !== teamId).map((s) => s.playerId),
  );
  if (gone.size === 0) return slots;
  let result: Slot[] = [...slots];
  for (const slot of slots) {
    if (gone.has(slot.playerId))
      result = removeSlot(result, slot.playerId).slots;
  }
  return result;
}

/** The rosters a page shows for its chosen teams. A team not chosen, or not in the export, has none. */
export interface PageRosters {
  readonly first: readonly Slot[] | null;
  readonly second: readonly Slot[] | null;
  readonly shared: SharedPlayer[];
}

/**
 * Two chosen teams are paired, so a shared player stands with one of them only. One team alone, or
 * the same team twice, keeps its roster as it is: nobody can be on both lists of one team.
 */
export function pageRosters(
  teams: TeamsFile,
  players: readonly Player[],
  first: number | null,
  second: number | null,
): PageRosters {
  const teamA =
    first === null ? undefined : teams.teams.find((t) => t.id === first);
  const teamB =
    second === null ? undefined : teams.teams.find((t) => t.id === second);
  if (first !== null && second !== null && first !== second && teamA && teamB) {
    const pair = pairRosters(teams, players, first, second);
    return { first: pair.first, second: pair.second, shared: pair.shared };
  }
  return {
    first: teamA?.roster ?? null,
    second: teamB?.roster ?? null,
    shared: [],
  };
}
