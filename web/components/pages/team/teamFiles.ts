/**
 * Looks things up in the files the team builder loads: names, positions, rosters and the lists
 * the pickers show. Plain functions over the loaded files; nothing here is a model number.
 */
import type { BoardPlayer } from "@/components/board/types";
import type { PickerPlayer } from "@/components/ui/PlayerPicker";
import { playerDetail, sharedNames } from "@/components/ui/playerDetail";
import type { TeamPickerTeam } from "@/components/ui/TeamPicker";
import type {
  FieldFile,
  Meta,
  Player,
  PlayersFile,
  Position,
  Slot,
  Team,
  TeamsFile,
} from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { KnownIds } from "@/lib/state/url";
import {
  type RosterState,
  firstVisitTeam,
  startingPlacement,
} from "@/components/pages/team/rosterState";
import type { TeamState } from "@/lib/state/url";

/** The files the team builder reads, loaded together. */
export interface TeamFiles {
  readonly players: PlayersFile;
  readonly teams: TeamsFile;
  readonly field: FieldFile;
  readonly meta: Meta;
}

/** The files, keyed by id. */
export interface FileIndex {
  readonly playerById: ReadonlyMap<number, Player>;
  readonly teamById: ReadonlyMap<number, Team>;
}

/** The three files the team pages need, asked for together. */
export async function loadTeamFiles(source: PageSource): Promise<TeamFiles> {
  const [players, teams, field, meta] = await Promise.all([
    source.data.loadPlayers(),
    source.data.loadTeams(),
    source.data.loadField(),
    source.data.loadMeta(),
  ]);
  return { players, teams, field, meta };
}

export function indexFiles(files: TeamFiles): FileIndex {
  return {
    playerById: new Map(files.players.players.map((p) => [p.id, p] as const)),
    teamById: new Map(files.teams.teams.map((t) => [t.id, t] as const)),
  };
}

/** What the link is checked against: the ids the team page uses. Seasons and era players are not needed. */
export function knownIds(files: TeamFiles): KnownIds {
  return {
    players: new Set(files.players.players.map((p) => p.id)),
    eraPlayers: new Set<number>(),
    teams: new Set(files.teams.teams.map((t) => t.id)),
    seasons: new Set<string>(),
  };
}

export function nameOf(index: FileIndex, playerId: number): string {
  return index.playerById.get(playerId)?.name ?? "A player";
}

export function positionOf(index: FileIndex, playerId: number): Position | null {
  return index.playerById.get(playerId)?.pos ?? null;
}

/** A team's real roster as slots, so a change never edits the file. */
export function rosterOf(team: Team): Slot[] {
  return team.roster.map((slot) => ({ playerId: slot.playerId, minutes: slot.minutes }));
}

/** The team a page opens with: the one the link names, else the first visit's team, else the first team. */
export function openingTeam(files: TeamFiles, teamId: number | null): Team | undefined {
  const index = indexFiles(files);
  const linked = teamId === null ? undefined : index.teamById.get(teamId);
  if (linked !== undefined) return linked;
  const best = firstVisitTeam(files.field, files.teams);
  return (best === null ? undefined : index.teamById.get(best)) ?? files.teams.teams[0];
}

/**
 * The minutes a player had in the file: the shares on every team list they are on, added up.
 * Each list holds a share of the same season, so the shares add up. Capped at 48 (a game) and kept to whole tenths.
 */
export function ownMinutes(files: TeamFiles, playerId: number): number {
  let tenths = 0;
  for (const team of files.teams.teams) {
    for (const slot of team.roster) {
      if (slot.playerId === playerId) tenths += Math.round(slot.minutes * 10);
    }
  }
  return Math.min(tenths, 480) / 10;
}

export function boardPlayers(players: readonly Player[]): BoardPlayer[] {
  return players.map((p) => ({ id: p.id, name: p.name, pos: p.pos, rated: p.draw !== null }));
}

/** Every player for the picker, with the reason a player on the team cannot be picked. */
export function pickerPlayers(players: readonly Player[], onTeam: ReadonlySet<number>): PickerPlayer[] {
  const shared = sharedNames(players);
  return players.map((p) => ({
    id: p.id,
    name: p.name,
    detail: `${playerDetail(p, shared.has(p.name))}, last played ${p.lastSeason}`,
    ...(onTeam.has(p.id) ? { disabledReason: "already on this team" } : {}),
  }));
}

export function teamOptions(teams: readonly Team[]): TeamPickerTeam[] {
  return teams.map((t) => ({ id: t.id, city: t.city, name: t.name, abbr: t.abbr }));
}

/** The state of a team with these players and floor, placed by the starting rule. */
export function teamStateFor(files: TeamFiles, team: Team, slots: readonly Slot[], floor: readonly number[]): RosterState {
  const index = indexFiles(files);
  return {
    team: team.id,
    slots,
    placement: startingPlacement(slots, (id) => positionOf(index, id), floor),
    note: { message: "", deltas: {} },
  };
}

/** The state a page opens with: the link's team and roster, or the default team's real roster. */
export function openingState(files: TeamFiles, start: TeamState): RosterState | undefined {
  const team = openingTeam(files, start.team);
  if (team === undefined) return undefined;
  const linked = start.slots.length > 0;
  return teamStateFor(files, team, linked ? start.slots : rosterOf(team), linked ? start.floor : []);
}
