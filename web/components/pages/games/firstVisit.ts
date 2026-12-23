import type { FieldFile, TeamsFile } from "@/lib/data/types";

/** The two teams a first visit starts with: the home side is the better of the two. */
export interface FirstVisit {
  readonly homeId: number;
  readonly awayId: number;
}

/**
 * The two teams with the best net rating in the newest season of the field file, counting only
 * teams that teams.json knows. Ties go to the lower team id, so the choice never changes between
 * runs. Null when fewer than two such teams exist: the page then starts with nobody chosen.
 */
export function firstVisitTeams(field: FieldFile, teams: TeamsFile): FirstVisit | null {
  const known = new Set(teams.teams.map((t) => t.id));
  const newest = field.seasons.reduce<string | null>(
    (latest, point) => (latest === null || point.season > latest ? point.season : latest),
    null,
  );
  if (newest === null) return null;
  const ranked = field.seasons
    .filter((point) => point.season === newest && known.has(point.teamId))
    .sort((a, b) => b.net - a.net || a.teamId - b.teamId);
  const [home, away] = ranked;
  if (home === undefined || away === undefined) return null;
  return { homeId: home.teamId, awayId: away.teamId };
}
