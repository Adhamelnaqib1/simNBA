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
  SeasonTeam,
  Slot,
  Team,
  TeamsFile,
} from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { KnownIds } from "@/lib/state/url";
import {
  type EditorView,
  type RosterState,
  firstVisitPick,
  reopenRoster,
  startingPlacement,
} from "@/components/pages/team/rosterState";
import { LINK_SEASON, type TeamState } from "@/lib/state/url";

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

/**
 * What the link is checked against: the ids the team page uses, and the years it has files for.
 * Era players are not needed here.
 */
export function knownIds(files: TeamFiles, seasons: readonly string[]): KnownIds {
  return {
    players: new Set(files.players.players.map((p) => p.id)),
    eraPlayers: new Set<number>(),
    teams: new Set(files.teams.teams.map((t) => t.id)),
    seasons: new Set(seasons),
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

/** The team the swap page opens with: the one the link names, else the first visit's team, else the first team. */
export function openingTeam(files: TeamFiles, teamId: number | null): Team | undefined {
  const index = indexFiles(files);
  const linked = teamId === null ? undefined : index.teamById.get(teamId);
  if (linked !== undefined) return linked;
  const best = firstVisit(files)?.teamId;
  return (best === undefined ? undefined : index.teamById.get(best)) ?? files.teams.teams[0];
}

/**
 * The team the first visit opens, in the season of teams.json (the season in progress, the one
 * Player swap opens): the franchise field.json picks, the best of the newest full season. When that
 * franchise is not in teams.json, the first team of teams.json.
 */
export function firstVisit(files: TeamFiles): { season: string; teamId: number } | undefined {
  const season = files.teams.season;
  const pick = firstVisitPick(files.field, files.teams);
  if (pick !== null) return { season, teamId: pick.teamId };
  const first = files.teams.teams[0];
  return first === undefined ? undefined : { season, teamId: first.id };
}

/**
 * The minutes a player had. The team's season comes first: when his name is on a roster of that
 * season (`seasonTeams`), the shares on those rosters add up. Otherwise the shares on the rosters
 * of teams.json, the current season. Either way, the shares of one season add up, capped at 48 (a
 * game) and kept to whole tenths. A player on neither list has 0 minutes, and the page says so.
 */
export function ownMinutes(files: TeamFiles, playerId: number, seasonTeams: readonly Team[] = []): number {
  const inSeason = minutesOn(seasonTeams, playerId);
  if (inSeason !== null) return inSeason;
  return minutesOn(files.teams.teams, playerId) ?? 0;
}

/** The shares of one player on these rosters, added up in whole tenths; null when no roster holds him. */
function minutesOn(teams: readonly Team[], playerId: number): number | null {
  let tenths = 0;
  let found = false;
  for (const team of teams) {
    for (const slot of team.roster) {
      if (slot.playerId !== playerId) continue;
      found = true;
      tenths += Math.round(slot.minutes * 10);
    }
  }
  return found ? Math.min(tenths, 480) / 10 : null;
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

/** The state of a team of a season with these players and floor, placed by the starting rule. */
export function teamStateFor(
  files: TeamFiles,
  season: string,
  team: Team,
  slots: readonly Slot[],
  floor: readonly number[],
): RosterState {
  const index = indexFiles(files);
  return {
    team: team.id,
    season,
    slots,
    placement: startingPlacement(slots, (id) => positionOf(index, id), floor),
    note: { message: "", deltas: {} },
  };
}

/** What the page opens with: the state, the teams of its season, and the sentences for what the link left out. */
export interface Opening {
  readonly roster: RosterState;
  /** The teams of the state's season, as its season file holds them. */
  readonly teams: readonly SeasonTeam[];
  /** One plain sentence per thing the link could not show as written. */
  readonly dropped: readonly string[];
}

/**
 * The state a page opens with. A linked team is looked up in its own season: its roster, and the
 * floor the link names, come from that season. When the season has no such team, the first visit's
 * team opens instead, with a sentence saying so. With no team in the link, the first visit's team
 * opens. The link's players are only used for the team they were written for.
 * Undefined when no team can be shown at all.
 */
export async function loadOpening(
  files: TeamFiles,
  start: TeamState,
  loadSeasonTeams: (season: string) => Promise<readonly SeasonTeam[]>,
): Promise<Opening | undefined> {
  if (start.team !== null) {
    // A link without a year means the season the link decoder defaults to.
    const season = start.season ?? LINK_SEASON;
    const teams = await loadSeasonTeams(season);
    const team = teams.find((t) => t.id === start.team);
    if (team !== undefined) {
      const linked = start.slots.length > 0;
      const roster = teamStateFor(files, season, team, linked ? start.slots : rosterOf(team), linked ? start.floor : []);
      return { roster, teams, dropped: [] };
    }
    const fallback = await openFirstVisit(files, loadSeasonTeams);
    if (fallback === undefined) return undefined;
    const missed = `${linkedName(files, start.team)} did not play in ${season}, so ${cityAndName(fallback.roster.team, fallback.teams)} is shown instead.`;
    const left = start.slots.length > 0 ? " The players in the link were left out." : "";
    return { ...fallback, dropped: [missed + left] };
  }
  return openFirstVisit(files, loadSeasonTeams);
}

/** The first visit's team, in its season, with no sentence. */
async function openFirstVisit(
  files: TeamFiles,
  loadSeasonTeams: (season: string) => Promise<readonly SeasonTeam[]>,
): Promise<Opening | undefined> {
  const first = firstVisit(files);
  if (first === undefined) return undefined;
  const teams = await loadSeasonTeams(first.season);
  const team = teams.find((t) => t.id === first.teamId) ?? teams[0];
  if (team === undefined) return undefined;
  return { roster: teamStateFor(files, first.season, team, rosterOf(team), []), teams, dropped: [] };
}

/** The name a team of a season is shown by: its city and name. */
function cityAndName(teamId: number, teams: readonly SeasonTeam[]): string {
  const team = teams.find((t) => t.id === teamId);
  return team === undefined ? "the first visit's team" : `${team.city} ${team.name}`;
}

/** The state a page seeds an editor with, from the editor's last view: its roster, teams and nothing dropped. */
export function openingOfView(view: EditorView): Opening {
  return { roster: reopenRoster(view), teams: view.teams, dropped: [] };
}

/** The name a link's team is known by in teams.json, or a plain "The team in the link" when it is not there. */
function linkedName(files: TeamFiles, teamId: number | null): string {
  const known = files.teams.teams.find((t) => t.id === teamId);
  return known === undefined ? "The team in the link" : `${known.city} ${known.name}`;
}
