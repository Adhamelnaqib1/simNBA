import { plain } from "@/components/ui/format";
import { cityName } from "@/components/ui/teamCity";
import { joinWords } from "@/components/ui/words";
import type { SharedPlayer } from "@/lib/state/pairRosters";
import type { Verdict, ToolPage } from "@/lib/data/types";
import type { Estimate } from "@/lib/results/types";

/** How many unrated players are named by name before the rest are counted. */
const NAMED_LIMIT = 5;

/** A change that rounds to 0.0 is no clear change, so no minus sign ever shows for it. */
function isLevel(x: number): boolean {
  return plain(Math.abs(x), 1) === "0.0";
}

/** The change in words, with the sign only as a word: "Better by 1.8", "Worse by 0.4". */
function headline(point: number): string {
  const shown = plain(Math.abs(point), 1);
  return point > 0 ? `Better by ${shown}` : `Worse by ${shown}`;
}

/** One end of a range in words: "2.0 worse", "5.6 better". Zero is said as "level". */
function endWords(x: number): string {
  const shown = plain(Math.abs(x), 1);
  if (shown === "0.0") return "level";
  return x > 0 ? `${shown} better` : `${shown} worse`;
}

/** Closes a sentence. A name such as "Tim Hardaway Jr." at its end already has the full stop. */
function closed(sentence: string): string {
  return sentence.endsWith(".") ? sentence : `${sentence}.`;
}

/**
 * A change in net rating as one plain sentence: the size and its direction in words, then the
 * likely range. The sign is never the only clue, and a minus is never shown as a hyphen.
 */
export function changeSentence(change: Estimate): string {
  if (isLevel(change.point) && isLevel(change.lo) && isLevel(change.hi)) return "No change.";
  if (isLevel(change.point)) {
    return `No clear change, likely between ${endWords(change.lo)} and ${endWords(change.hi)}.`;
  }
  return `${headline(change.point)}, likely between ${endWords(change.lo)} and ${endWords(change.hi)}.`;
}

/** One line per side drawn from its minutes, or one line for both. Names ending in s take a bare apostrophe. */
export function fiveLines(
  home: { readonly name: string; readonly sampled: boolean },
  away: { readonly name: string; readonly sampled: boolean },
): string[] {
  if (home.sampled && away.sampled) return ["Both teams' fives are drawn from their minutes."];
  return [home, away]
    .filter((side) => side.sampled)
    .map((side) => `${side.name}${side.name.endsWith("s") ? "'" : "'s"} fives are drawn from its minutes.`);
}

/** How the simulator did against one simpler method, as the words that follow "it". */
const OUTCOME: Record<Verdict, string> = {
  beats: "beat",
  ties: "did about as well as",
  loses: "did worse than",
};

/**
 * One sentence from the two meta.json test rows tagged for the simulator, or null unless there are
 * exactly two. Rows are read in file order, so a mixed pair names the first, then the other.
 */
export function simulatorTestSentence(
  tests: readonly { readonly pages: readonly ToolPage[]; readonly verdict: Verdict }[],
): string | null {
  const rows = tests.filter((t) => t.pages.includes("simulator"));
  if (rows.length !== 2) return null;
  const [first, second] = rows;
  if (first === undefined || second === undefined) return null;
  if (first.verdict === second.verdict) {
    return `In tests it ${OUTCOME[first.verdict]} two simpler methods.`;
  }
  return `In tests it ${OUTCOME[first.verdict]} one simpler method and ${OUTCOME[second.verdict]} the other.`;
}

/**
 * The line naming players with no rating, who count as 0. Five names at most, then how many more.
 * Null when every player has a rating, so the page has no line to show.
 */
export function unratedSentence(names: readonly string[]): string | null {
  if (names.length === 0) return null;
  const named = names.slice(0, NAMED_LIMIT);
  const more = names.length - named.length;
  const items = more > 0 ? [...named, `${more} more`] : [...named];
  return closed(`No rating, counted as 0: ${joinWords(items)}`);
}

/**
 * The line for players who came in with the trade and get 0 minutes here: the fix is named, so a
 * reader knows where to set them. Null when no incoming player is at 0.
 */
export function zeroMinutesSentence(names: readonly string[]): string | null {
  if (names.length === 0) return null;
  const subject = names.length === 1 ? `${names[0]} has` : `${joinWords([...names])} have`;
  return `${subject} 0 minutes here. Set them with Change minutes.`;
}

/** A team as a page names it: its place (the city) and its nickname. */
export interface TeamPlace {
  readonly city: string;
  readonly name: string;
}

/**
 * The two teams' names on a page: their place alone, or place and name when both would show the same
 * place, so "LA Clippers against Los Angeles Lakers" never reads "LA against Los Angeles". An empty
 * string for a team not chosen yet.
 */
export function pageNames(a: TeamPlace | null, b: TeamPlace | null): readonly [string, string] {
  const same = a !== null && b !== null && cityName(a) === cityName(b);
  const label = (team: TeamPlace | null): string => {
    if (team === null) return "";
    return same ? `${cityName(team)} ${team.name}` : cityName(team);
  };
  return [label(a), label(b)];
}

/**
 * The line under a page's heads when players are shared: each one counts for the later team only.
 * Names keep the roster order of the first team; one player gets a sentence alone.
 */
export function sharedSentence(
  shared: readonly SharedPlayer[],
  season: string,
  nameOf: (id: number) => string,
  labelOf: (teamId: number) => string,
): string | null {
  if (shared.length === 0) return null;
  if (shared.length === 1) {
    const [only] = shared;
    if (only === undefined) return null;
    return `${nameOf(only.playerId)} played for both teams in ${season} and counts for ${labelOf(only.keptBy)} here, the later one.`;
  }
  const groups = new Map<number, string[]>();
  for (const s of shared) {
    groups.set(s.keptBy, [...(groups.get(s.keptBy) ?? []), nameOf(s.playerId)]);
  }
  const lists = [...groups].map(([teamId, names]) => `${labelOf(teamId)} has ${joinWords(names)}`);
  return closed(
    `${shared.length} players played for both teams in ${season}. Each counts only for the later one: ${lists.join("; ")}`,
  );
}

/** A link sends a player who counts for the other team of the pair; the sentence says which one. */
export function sharedLinkSentence(name: string, keptLabel: string): string {
  return `${name} now counts for ${keptLabel}, so that part of the link was left out.`;
}

/** The line under the boards: how a court starts when a team is chosen, named with the season the data is from. */
export function courtsSentence(season: string): string {
  return `When you choose a team, the five who played the most minutes in ${season} start.`;
}

/** A side's team as the simulator names it: its place and nickname, the team's id and the season it is from. */
export interface SidePlace extends TeamPlace {
  readonly id: number;
  readonly season: string;
}

/**
 * The two sides' names in the simulator's labels and histogram. A team's place alone, or place and
 * nickname when the two places are the same (pageNames). Each side uses its own team's city, so one
 * franchise id with two cities (Seattle and Oklahoma City) reads right in both orders. The year is
 * added to both when the sides are one franchise or are in different years, so "Miami 2012-13" and
 * "Miami 2025-26" never read alike. The very same team twice is told apart by "(home)" and "(away)".
 */
export function sideNames(home: SidePlace, away: SidePlace): readonly [string, string] {
  if (home.id === away.id) {
    if (home.season === away.season) {
      return [`${cityName(home)} ${home.season} (home)`, `${cityName(away)} ${away.season} (away)`];
    }
    return [`${cityName(home)} ${home.season}`, `${cityName(away)} ${away.season}`];
  }
  const [homeName, awayName] = pageNames(home, away);
  if (home.season === away.season) return [homeName, awayName];
  return [`${homeName} ${home.season}`, `${awayName} ${away.season}`];
}

/**
 * The line under the title: where the home side plays. The very same team twice is named without the
 * "(home)" label, so the line never reads "home plays at home".
 */
export function homeNote(home: SidePlace, away: SidePlace, homeName: string): string {
  const bare = home.id === away.id && home.season === away.season ? `${cityName(home)} ${home.season}` : homeName;
  return `${bare} plays at home.`;
}

/** The one sentence on the simulator that says how players of different years are compared. */
export function ratingYearsSentence(): string {
  return "Players of different years are compared by one rating per player, for all his years, in today's league.";
}

/** The line under the simulator's sides: the five start for a team, whichever season it is from. */
export function simCourtsSentence(): string {
  return "When you choose a team, the five who played the most minutes in its season start.";
}
