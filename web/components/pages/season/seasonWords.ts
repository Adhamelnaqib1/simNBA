/**
 * The sentences of the season page. Plain words, no dashes: each rule that writes a number or a
 * claim has a test. Wins are whole numbers in a range and one decimal as an average; a share is a
 * whole percentage, so "under 1%" and "over 99%" never read as impossible or certain.
 */
import { count, plain, sharePercent } from "@/components/ui/format";
import { joinWords } from "@/components/ui/words";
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
 * The season model's test against last season's win share, in one short paragraph: the miss, the
 * baseline, the count inside the range, the seasons held out, and that it used real minutes.
 */
export function testParagraph(test: SeasonIndex["test"]): string {
  return `Held-out seasons ${test.heldout}: the average miss was ${plain(test.rmse, 1)} wins, and last season's win share missed by ${plain(test.baselineRmse, 1)}, so it ${OUTCOME[test.verdict]} that baseline. ${count(test.held)} of ${count(test.n)} real win totals were inside the model's 95% range. The test used real minutes, so it checks strength against wins, not a forecast made before the season.`;
}

/** Players with no rating, named and counted as average. Null when everyone has a rating. */
export function unratedLine(names: readonly string[]): string | null {
  if (names.length === 0) return null;
  const named = names.slice(0, NAMED_LIMIT);
  const more = names.length - named.length;
  const items = more > 0 ? [...named, `${more} more`] : [...named];
  return `No rating, so counted as an average player: ${joinWords(items)}.`;
}

/**
 * What the minutes are. A season in progress (`current`) uses its minutes so far, and every game is
 * still played from the first one. The built team's minutes and the season played are each named,
 * so a built team from one year and a season played in another read correctly.
 */
export function minutesLines(playing: string, builtSeason: string, current: string, games: number): string[] {
  const lines: string[] = [];
  if (playing === current) {
    lines.push(
      `For ${playing} the minutes are only those so far. All ${count(games)} games are played from the first one, and results so far do not count.`,
    );
  } else {
    lines.push("Every team plays with the minutes its players really had in the season it plays.");
  }
  if (builtSeason === current && playing !== current) {
    lines.push(`Your team's minutes are only those so far in ${builtSeason}.`);
  }
  return lines;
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
