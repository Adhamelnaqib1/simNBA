/**
 * Where the season page starts: the built team from its link (or the first visit), the season it
 * plays and the team that season's file says it replaces. A link that names a team the season did
 * not have is answered with a sentence, never with a silent change.
 */
import { loadOpening, type Opening, type TeamFiles } from "@/components/pages/team/teamFiles";
import { defaultReplaces, replacesFor } from "@/components/pages/season/seasonRules";
import type { SeasonFile, SeasonTeam, Team } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { KnownIds, SeasonState } from "@/lib/state/url";

/** The state a season page opens with, once its files are read. */
export interface SeasonStart {
  readonly opening: Opening;
  /** The season the team plays. */
  readonly playing: string;
  /** The season file of `playing`: its teams, schedule and records. */
  readonly file: SeasonFile;
  /** The team of `playing` that the built team takes the place of. */
  readonly replaces: number;
  /** One sentence per thing the link named that the page could not use. */
  readonly dropped: readonly string[];
}

/** The ids a link may name: every team of teams.json and every team of field.json, in any season. */
export function seasonKnownIds(files: TeamFiles, seasons: readonly string[]): KnownIds {
  const teams = new Set<number>(files.teams.teams.map((t) => t.id));
  for (const point of files.field.seasons) teams.add(point.teamId);
  return {
    players: new Set(files.players.players.map((p) => p.id)),
    eraPlayers: new Set<number>(),
    teams,
    seasons: new Set(seasons),
  };
}

/** The teams of one season, from its season file, as the team builder's picker and openings read them. */
export function seasonTeamsOf(source: PageSource): (season: string) => Promise<SeasonTeam[]> {
  return async (season) => [...(await source.data.loadSeason(season)).teams];
}

/** A team's name as the link's sentences give it: from teams.json, else a plain phrase. */
function linkedName(files: TeamFiles, teamId: number): string {
  const known: Team | undefined = files.teams.teams.find((t) => t.id === teamId);
  return known === undefined ? "The team in the link" : `${known.city} ${known.name}`;
}

/**
 * The page's state from its link. The built team opens as the team builder opens it (its link, its
 * season, or the first visit). The season is the link's, else the built team's. The replaced team is
 * the link's when that team played the season; a link without one takes the built franchise, or the
 * season's first team. Undefined when no team can be shown.
 */
export async function loadSeasonStart(
  source: PageSource,
  files: TeamFiles,
  link: SeasonState,
): Promise<SeasonStart | undefined> {
  const opening = await loadOpening(
    files,
    { team: link.team, season: link.season, slots: link.slots, floor: link.floor },
    seasonTeamsOf(source),
  );
  if (opening === undefined) return undefined;
  const playing = link.in ?? opening.roster.season;
  const file = await source.data.loadSeason(playing);
  if (link.replaces === null) {
    const replaces = defaultReplaces(opening.roster.team, file.teams);
    return { opening, playing, file, replaces, dropped: opening.dropped };
  }
  const named = replacesFor(
    { id: link.replaces, name: linkedName(files, link.replaces) },
    playing,
    file.teams,
  );
  const dropped = named.sentence === null ? opening.dropped : [...opening.dropped, named.sentence];
  return { opening, playing, file, replaces: named.replaces, dropped };
}
