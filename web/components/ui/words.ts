import type { Tier } from "@/lib/data/types";

/** The data tiers in the words a reader sees. Names are never shown raw. */
const TIER_WORDS: Record<Tier, string> = {
  pbp: "play-by-play",
  rotation: "rotation data",
  box: "box scores",
  "shot zones": "shot zones",
  tracking: "player tracking",
  "play types": "play types",
};

/**
 * The season in which some games have no play-by-play. Their minutes come from the games that have
 * it, so a player who played only in the others has no slot (see docs/plans and the export tests).
 */
export const PARTIAL_PBP_SEASON = "1996-97";

/**
 * One sentence about PARTIAL_PBP_SEASON, when a team or season on the page is that season. Null for
 * every other season, so the page says nothing about it.
 */
export function partialPbpLine(seasons: readonly (string | null)[]): string | null {
  if (!seasons.includes(PARTIAL_PBP_SEASON)) return null;
  return `Some ${PARTIAL_PBP_SEASON} games have no play-by-play, so the minutes come from the games that do.`;
}

/** A list in words: "a", "a and b", "a, b and c". */
export function joinWords(items: readonly string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** The data tiers an answer used, in words. */
export function tierWords(tiers: readonly Tier[]): string {
  return joinWords(tiers.map((tier) => TIER_WORDS[tier]));
}

/**
 * The season model's held-out seasons were scored a second time, after the ratings were refitted.
 * This sentence names them, so it goes wrong if the held-out seasons change: the real-export test
 * in tests/unit/seasonIndex.test.ts checks the held-out seasons against it.
 */
export const TWICE_SCORED_SENTENCE =
  "These two seasons were scored twice: the second time after the ratings were refitted from 1996-97, with the same method.";
