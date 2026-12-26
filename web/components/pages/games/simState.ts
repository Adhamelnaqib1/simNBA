import type { EditorView } from "@/components/pages/team/rosterState";
import { type Opening, type TeamFiles, rosterOf, teamStateFor } from "@/components/pages/team/teamFiles";
import { rankedFirstVisit } from "@/components/pages/games/firstVisit";
import type { SeasonTeam } from "@/lib/data/types";
import { LINK_SEASON, MAX_SEED, type SideState, type SimState, encodeSim } from "@/lib/state/url";

/** Loads the teams of one season, from its season file. */
export type SeasonLoader = (season: string) => Promise<readonly SeasonTeam[]>;

/** One side's team and season: where a side starts when the link does not name it. */
export interface SideChoice {
  readonly season: string;
  readonly teamId: number;
}

/** The two teams a first visit starts with: the home side and the away side. */
export interface SimDefaults {
  readonly home: SideChoice;
  readonly away: SideChoice;
}

/** The two editors on the page. Each keeps its own roster, history and board; a swap only says which is home. */
export type EditorKey = "first" | "second";

/** The state of both editors. */
export interface Views {
  readonly first: EditorView;
  readonly second: EditorView;
}

/** The editor on the home side and the one on the away side. */
export interface Pair {
  readonly home: EditorView;
  readonly away: EditorView;
}

/** The editor that is not `key`. */
export function otherKey(key: EditorKey): EditorKey {
  return key === "first" ? "second" : "first";
}

/** Which editors stand home and away, as the page's own views. */
export function pairOf(views: Views, homeKey: EditorKey): Pair {
  return { home: views[homeKey], away: views[otherKey(homeKey)] };
}

/** One editor's view as one side of the simulator: its team, its season and its minutes. */
export function sideOf(view: EditorView): SideState {
  return { team: view.state.team, season: view.state.season, slots: view.state.slots };
}

/** The seed New games moves to: the next one, and back to 0 after MAX_SEED, the largest the link holds. */
export function nextSeed(seed: number): number {
  return seed >= MAX_SEED ? 0 : seed + 1;
}

/** The state the engine is asked: both sides and the seed. */
export function simStateOf(pair: Pair, seed: number): SimState {
  return { home: sideOf(pair.home), away: sideOf(pair.away), seed };
}

function sideSubject(side: SideState): string {
  return `${side.team ?? "none"}@${side.season ?? "none"}`;
}

/**
 * What a question is about: both teams and both years. A result of another year is never kept under
 * a new title, so the years are part of the subject.
 */
export function subjectOf(state: SimState): string {
  return `${sideSubject(state.home)}|${sideSubject(state.away)}`;
}

/** Whether the result on screen was played with other sides or another seed than the page now holds. */
export function isStale(played: SimState | null, state: SimState): boolean {
  return played !== null && encodeSim(played) !== encodeSim(state);
}

/**
 * The first visit's two teams, both in teams.json's season: the Team builder's team for home (the
 * same rule), then the next best franchise for away. Undefined when teams.json has fewer than two teams.
 */
export function simDefaults(files: TeamFiles): SimDefaults | undefined {
  const season = files.teams.season;
  const ranked = rankedFirstVisit(files.field, files.teams);
  const home = ranked[0] ?? files.teams.teams[0]?.id;
  if (home === undefined) return undefined;
  const away = ranked.find((id) => id !== home) ?? files.teams.teams.find((t) => t.id !== home)?.id;
  if (away === undefined) return undefined;
  return { home: { season, teamId: home }, away: { season, teamId: away } };
}

/** A team's name as teams.json has it, or a plain phrase when the team is not in it. */
function nameIn(files: TeamFiles, teamId: number): string {
  const team = files.teams.teams.find((t) => t.id === teamId);
  return team === undefined ? "The team in the link" : `${team.city} ${team.name}`;
}

/** A side's first view: the team of its choice, with its real roster in its season. */
async function openChoice(files: TeamFiles, choice: SideChoice, loadTeams: SeasonLoader): Promise<Opening> {
  const teams = await loadTeams(choice.season);
  const team = teams.find((t) => t.id === choice.teamId);
  if (team === undefined) throw new Error(`The data has no team ${choice.teamId} in ${choice.season}.`);
  return { roster: teamStateFor(files, choice.season, team, rosterOf(team), []), teams, dropped: [] };
}

/**
 * Where one side starts. A linked team is looked up in the season its link names (2025-26 when the
 * link has no year), with the link's minutes when it has any. When that season has no such team, the
 * side starts on its default with a sentence saying so. A side the link does not name starts on its default.
 */
export async function openSide(
  files: TeamFiles,
  link: SideState,
  fallback: SideChoice,
  loadTeams: SeasonLoader,
): Promise<Opening> {
  const linkedTeam = link.team;
  if (linkedTeam === null) return openChoice(files, fallback, loadTeams);
  const season = link.season ?? LINK_SEASON;
  const teams = await loadTeams(season);
  const team = teams.find((t) => t.id === linkedTeam);
  if (team !== undefined) {
    const slots = link.slots.length > 0 ? link.slots : rosterOf(team);
    return { roster: teamStateFor(files, season, team, slots, []), teams, dropped: [] };
  }
  const shown = await openChoice(files, fallback, loadTeams);
  const left = link.slots.length > 0 ? " The players in the link were left out." : "";
  const missed =
    `${nameIn(files, linkedTeam)} did not play in ${season}, ` +
    `so ${nameIn(files, shown.roster.team)} in ${shown.roster.season} is shown instead.${left}`;
  return { ...shown, dropped: [missed] };
}

/** The openings of both sides, each from its own season. */
export interface SimOpenings {
  readonly home: Opening;
  readonly away: Opening;
}

/** A side the link does not name takes its default, unless that is the other side's team: then the other default. */
function avoiding(own: SimDefaults["home"], other: SimDefaults["home"], otherTeam: number): SimDefaults["home"] {
  return own.teamId === otherTeam ? other : own;
}

/**
 * Opens both sides of a link: each side's team, season and minutes, or its default. A side the link
 * does not name never takes the other side's franchise. Both sides load at once unless exactly one is
 * named: then the unnamed side waits for the named one, so it can avoid its team. Two named sides may
 * be one franchise, since the link asked for it.
 */
export async function openSimulator(
  files: TeamFiles,
  link: SimState,
  defaults: SimDefaults,
  loadTeams: SeasonLoader,
): Promise<SimOpenings> {
  const homeNamed = link.home.team !== null;
  const awayNamed = link.away.team !== null;
  if (homeNamed === awayNamed) {
    const [home, away] = await Promise.all([
      openSide(files, link.home, defaults.home, loadTeams),
      openSide(files, link.away, defaults.away, loadTeams),
    ]);
    return { home, away };
  }
  if (!homeNamed) {
    const away = await openSide(files, link.away, defaults.away, loadTeams);
    const home = await openSide(files, link.home, avoiding(defaults.home, defaults.away, away.roster.team), loadTeams);
    return { home, away };
  }
  const home = await openSide(files, link.home, defaults.home, loadTeams);
  const away = await openSide(files, link.away, avoiding(defaults.away, defaults.home, home.roster.team), loadTeams);
  return { home, away };
}
