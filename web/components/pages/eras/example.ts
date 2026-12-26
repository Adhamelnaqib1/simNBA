import type { FirstVisit } from "@/components/pages/games/firstVisit";
import { firstVisitTeams } from "@/components/pages/games/firstVisit";
import type { EraPlayer, FieldFile, TeamsFile } from "@/lib/data/types";
import type { Decoded, EraState, FitState } from "@/lib/state/url";

/**
 * The player the Era machine opens with when the address names nothing. It is only an example of
 * what the tool shows, not a pick the site makes for anyone: Michael Jordan.
 */
export const EXAMPLE_PLAYER_ID = 893;
/** The season the example player is moved from; the move goes to the last season in the index. */
export const EXAMPLE_FROM_SEASON = "1995-96";

/** The example move, or null when the example player or its season is not in the files. */
export function eraExample(players: readonly EraPlayer[], seasons: readonly string[]): EraState | null {
  const player = players.find((p) => p.id === EXAMPLE_PLAYER_ID);
  const from = seasons.indexOf(EXAMPLE_FROM_SEASON);
  const to = seasons[seasons.length - 1];
  if (player === undefined || from === -1 || to === undefined || to === EXAMPLE_FROM_SEASON) return null;
  if (!player.seasons.includes(from)) return null;
  return { player: EXAMPLE_PLAYER_ID, from: EXAMPLE_FROM_SEASON, to };
}

/**
 * The System fit example: the most-minutes player of the first visit's best team who has fit data,
 * shown on the second team of the first visit. Null when no one on the best team has fit data.
 */
export function fitExample(
  field: FieldFile,
  teams: TeamsFile,
  fitPlayerIds: ReadonlySet<number>,
): FitState | null {
  const first: FirstVisit | null = firstVisitTeams(field, teams);
  if (first === null) return null;
  const best = teams.teams.find((t) => t.id === first.homeId);
  const fitted = [...(best?.roster ?? [])]
    .filter((slot) => fitPlayerIds.has(slot.playerId))
    .sort((a, b) => b.minutes - a.minutes || a.playerId - b.playerId);
  const player = fitted[0];
  if (player === undefined) return null;
  return { player: player.playerId, team: first.awayId };
}

/**
 * The example when the address holds no part at all. Any part of the link, even a broken one, keeps
 * the page as the link has it.
 */
export function opensWithExample<S>(decoded: Decoded<S>, search: string, example: S | null): Decoded<S> {
  if (example === null || !addressIsBare(search)) return decoded;
  return { state: example, dropped: [] };
}

/** Whether the address holds no part at all, a broken one included. */
export function addressIsBare(search: string): boolean {
  return [...new URLSearchParams(search).keys()].length === 0;
}
