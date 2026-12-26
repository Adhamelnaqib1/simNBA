/**
 * The season page's rules, as plain functions: which result belongs to the choice on screen, which
 * team is replaced when a year is chosen, and what is said when it is not the team asked for. No
 * model maths here: the engine answers the questions.
 */
import { seasonFallbackLine } from "@/components/pages/season/seasonWords";
import type { SeasonTeam } from "@/lib/data/types";
import { type SeasonState, encodeSeason } from "@/lib/state/url";

/** The team a season page replaces, and the sentence said when it is not the one asked for. */
export interface Replaces {
  readonly replaces: number;
  /** One sentence on what was changed, or null when the team asked for was kept. */
  readonly sentence: string | null;
}

/**
 * What a result is about: the built team, its season, the season played and the team replaced.
 * A result is shown only under the same subject; a change of subject removes it.
 */
export function subjectKey(state: Pick<SeasonState, "team" | "season" | "in" | "replaces">): string {
  return `${state.team ?? "none"}|${state.season ?? "none"}|${state.in ?? "none"}|${state.replaces ?? "none"}`;
}

/**
 * The part of the address the engine answers from: everything but the floor, which only places the
 * players on the court. Two states with the same key give the same season.
 */
export function answerKey(state: SeasonState): string {
  return encodeSeason({ ...state, floor: [] });
}

/** Whether a result on screen was worked out for something other than the choice now shown. */
export function isStale(played: SeasonState | null, current: SeasonState): boolean {
  return played !== null && answerKey(played) !== answerKey(current);
}

/**
 * The team a season replaces when none is named: the built team's own franchise when it played that
 * season, else the season's first team. The season file always holds a team, so an empty list is a bug.
 */
export function defaultReplaces(builtId: number | null, teams: readonly SeasonTeam[]): number {
  const first = teams[0];
  if (first === undefined) throw new RangeError("A season with no teams cannot be played.");
  if (builtId !== null && teams.some((team) => team.id === builtId)) return builtId;
  return first.id;
}

/**
 * The team a season replaces, when the team wanted is `wanted`. The same franchise is kept when it
 * played that season. Otherwise the season's first team takes its place, and one sentence says so.
 * `name` is how the wanted team is named on the page, for that sentence.
 */
export function replacesFor(
  wanted: { readonly id: number | null; readonly name: string },
  season: string,
  teams: readonly SeasonTeam[],
): Replaces {
  if (wanted.id === null) return { replaces: defaultReplaces(null, teams), sentence: null };
  if (teams.some((team) => team.id === wanted.id)) return { replaces: wanted.id, sentence: null };
  const replaces = defaultReplaces(null, teams);
  const first = teams.find((team) => team.id === replaces);
  const firstName = first === undefined ? "" : `${first.city} ${first.name}`;
  return { replaces, sentence: seasonFallbackLine(wanted.name, season, firstName) };
}
