/**
 * The words the team builder shows above its result: the title and the note under it. Plain
 * functions of the season and the data's dates, so each rule has a test.
 */

const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
] as const;

/**
 * An ISO date (YYYY-MM-DD) in words, for example "26 December 2026". The parts are read from the
 * text, not through a Date, so no time zone can move the day.
 */
export function asOfWords(asOf: string): string {
  const [year, month, day] = asOf.split("-");
  const monthName = MONTHS[Number(month) - 1];
  return `${Number(day)} ${monthName ?? month} ${year}`;
}

/** "Miami, 2012-13" for a real roster; "Miami 2012-13, your version" once it is edited. */
export function teamTitle(city: string, season: string, real: boolean): string {
  return real ? `${city}, ${season}` : `${city} ${season}, your version`;
}

/** Where a season stands: the season the rosters are read for, and the newest one that is over. */
export interface SeasonPlace {
  readonly season: string;
  /** The season of the rosters the site reads: its minutes are so far, not the full season. */
  readonly current: string;
  /** The newest season that is over. */
  readonly newestFull: string | undefined;
  /** The ISO date the rosters were read. */
  readonly asOf: string;
}

/**
 * The line under the title. The season in progress says when its rosters were read; the newest
 * full season keeps the note it always had; an older season says the rating is against today's league.
 */
export function teamNote(place: SeasonPlace): string {
  if (place.season === place.current) {
    return `Rosters of ${asOfWords(place.asOf)}, minutes so far this season.`;
  }
  if (place.season === place.newestFull) {
    return `How good this group should be from here, not how it did in ${place.season}.`;
  }
  return "How good this group should be against today's league, with one rating per player for all his years.";
}

/**
 * A dialog's heading, with the side of the editor it belongs to: "Choose a team, home" beside an
 * editor named "Home team". A lone editor, named "Team", keeps the heading as it is.
 */
export function dialogHeading(heading: string, editorName: string): string {
  if (!editorName.endsWith(" team")) return heading;
  return `${heading}, ${editorName.slice(0, -" team".length).toLowerCase()}`;
}
