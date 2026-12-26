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

/** A list in words: "a", "a and b", "a, b and c". */
export function joinWords(items: readonly string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** The data tiers an answer used, in words. */
export function tierWords(tiers: readonly Tier[]): string {
  return joinWords(tiers.map((tier) => TIER_WORDS[tier]));
}
