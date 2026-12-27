/**
 * The sentences of the season page. Plain words, no dashes: each rule that writes a number or a
 * claim has a test. Wins are whole numbers in a range and one decimal as an average; a share is a
 * whole percentage, so "under 1%" and "over 99%" never read as impossible or certain.
 */
import { count, plain, sharePercent } from "@/components/ui/format";
import { joinWords } from "@/components/ui/words";
import { asOfWords } from "@/components/pages/team/teamWords";
import type { Conference, SeasonIndex } from "@/lib/data/types";
import type { Estimate, SeasonAnswer } from "@/lib/results/types";

/** How many unrated players are named before the rest are counted. */
const NAMED_LIMIT = 5;

/** What each verdict says of the season model against last season's win share. */
const OUTCOME: Record<SeasonIndex["test"]["verdict"], string> = {
  beats: "did better than",
  ties: "did about as well as",
  loses: "did worse than",
};

/** Said on every result: no playoffs, and the top eight is not a playoff place with a play-in. */
export const PLAYOFFS_LINE =
  "No playoffs are played. In years with a play-in, the top eight is not a playoff place.";

/** Said when the season is played: the average wins and the range, in whole numbers. */
export function usuallyBetween(wins: Estimate): string {
  return `Usually between ${plain(wins.lo, 0)} and ${plain(wins.hi, 0)} wins if the season is played again.`;
}

/** The number of regular-season games the team plays. */
export function gamesLine(games: number): string {
  return `Plays ${count(games)} regular-season games.`;
}

/** The replaced team's real record that year, or that the season is not over, as it is in 2026-27. */
export function realRecordLine(city: string, record: { readonly w: number; readonly l: number } | null): string {
  if (record === null) return `The season is not over, so ${city} has no real record yet.`;
  return `${city} really won ${count(record.w)} and lost ${count(record.l)}.`;
}

/** The place in the conference: the average, the share first and the share in the top eight, then the playoff note. */
export function placeLines(conf: Conference, place: SeasonAnswer["place"]): string[] {
  return [
    `Average place in the ${conf}: ${plain(place.average, 1)}, where 1 is first.`,
    `Finishes first in ${sharePercent(place.first)} of seasons.`,
    `Makes the top eight in ${sharePercent(place.topEight)} of seasons.`,
    PLAYOFFS_LINE,
  ];
}

/**
 * The season model's test against last season's win share, in one short paragraph. The seasons held
 * out come from the file's own words; `ratings` says where the page's ratings go past the test.
 */
export function testParagraph(test: SeasonIndex["test"], ratings: string): string {
  return `${test.heldout}: the typical miss was ${plain(test.rmse, 1)} wins, against ${plain(test.baselineRmse, 1)} for last season's win share, so it ${OUTCOME[test.verdict]} that baseline. ${count(test.held)} of ${count(test.n)} real win totals (${sharePercent(test.n === 0 ? 0 : test.held / test.n)}) were inside the range, which aims at 95%. The test used the real minutes of those seasons, so it is not a forecast made before a season. These two seasons were scored twice: the second time after the ratings were refitted from 1996-97, with the same method. ${ratings}`;
}

/**
 * The season model plays each game with one margin, not the Simulator's possessions, so its chance
 * for one game can differ from the Simulator's. Said here so the two pages are not read as disagreeing.
 */
export function singleGameLine(): string {
  return "Each game uses a simpler model than the Simulator, so the chance of the same game can differ between the two pages.";
}

/**
 * Where the page's ratings go past the test's: the seasons after the last one the test trained on,
 * up to the last season the ratings cover. `seasons` is every season, newest first.
 */
export function ratingsSentence(testedThrough: string, lastRated: string, seasons: readonly string[]): string {
  const after = seasons.filter((season) => season > testedThrough && season <= lastRated).reverse();
  if (after.length === 0) return `The test's ratings and the page's both stop at ${testedThrough}.`;
  return `The test's ratings stopped at ${testedThrough}; the page's also cover ${joinWords(after)}.`;
}

/**
 * The players on the other teams with no rating, counted as 0, for the season played. Null when
 * there are none, so the page says nothing rather than "0 players". Counting as 0 is below the
 * average player on the floor, so the sentence says so.
 */
export function unratedOpponentsLine(total: number, season: string): string | null {
  if (total === 0) return null;
  const one = total === 1;
  return `${count(total)} ${one ? "player" : "players"} on the other teams in ${season} ${one ? "has" : "have"} no rating and ${one ? "is" : "are"} counted as 0, which is below the average player on the floor.`;
}

/** Players with no rating, named and counted as 0. Null when everyone has a rating. */
export function unratedLine(names: readonly string[]): string | null {
  if (names.length === 0) return null;
  const named = names.slice(0, NAMED_LIMIT);
  const more = names.length - named.length;
  const items = more > 0 ? [...named, `${more} more`] : [...named];
  return `No rating, so counted as 0, which is below the average player on the floor: ${joinWords(items)}.`;
}

/**
 * What the minutes are. A season in progress (`current`) uses its minutes so far, and every game is
 * still played from the first one. The built team's minutes and the season played are each named,
 * so a built team from one year and a season played in another read correctly.
 */
export function minutesLines(playing: string, builtSeason: string, current: string, games: number, real: boolean): string[] {
  const own = "Your team plays with the minutes shown above.";
  if (playing === current) {
    const fromFirst = `All ${count(games)} games are played from the first one, and results so far do not count.`;
    // Only a real roster of this season has its minutes so far. An edited team, or one of another year, has its own.
    if (builtSeason === current && real) return [`For ${playing} the minutes are only those so far. ${fromFirst}`];
    return [`For ${playing} the other teams' minutes are only those so far. ${fromFirst} ${own}`];
  }
  const other = `Every other team plays with the minutes its players really had in the season it plays. ${own}`;
  // An edited team's minutes are its own, so only a real roster of the season so far is said to be partial.
  return [builtSeason === current && real ? `${other} Your team's minutes are only those so far in ${builtSeason}.` : other];
}

/**
 * The line under the page's title. An edited team says where its roster started. A real roster of the
 * season in progress says when its rosters were read; any other real roster says whose roster and
 * minutes they are, and the one rating.
 */
export function seasonNote(builtSeason: string, current: string, asOf: string, real: boolean): string {
  const rating = "one rating per player for all his years.";
  if (!real) {
    const start = builtSeason === current ? `the rosters of ${asOfWords(asOf)}` : `the ${builtSeason} roster`;
    return `Started from ${start}; ${rating}`;
  }
  if (builtSeason === current) return `Rosters of ${asOfWords(asOf)}, minutes so far this season.`;
  return `The roster and minutes are those of ${builtSeason}; ${rating}`;
}

/** The seed in words: the same choices always give the same seasons. */
export function seedLine(seed: number): string {
  return `Seed ${seed}: the same choices give the same seasons.`;
}

/** Said when a link or a year names a team that did not play that season. */
export function seasonFallbackLine(wanted: string, season: string, first: string): string {
  return `${wanted} did not play in ${season}, so ${first} is the team it replaces.`;
}

/** The chart's and table's caption: how many simulated seasons the numbers are from. */
export function basisLine(seasons: number): string {
  return `From ${count(seasons)} simulated seasons.`;
}

/** The result's title: the built team's city, with its season when that is not the season played. */
export function resultTitle(city: string, builtSeason: string, playing: string): string {
  const label = builtSeason === playing ? city : standingName(city, builtSeason);
  return `${label} in the ${playing} season`;
}

/** A team's name in the standings: its city and the season it is built from, so two years read apart. */
export function standingName(city: string, builtSeason: string): string {
  return `${city} ${builtSeason}`;
}

/** An average number of wins, one decimal. */
export function averageWins(point: number): string {
  return plain(point, 1);
}
