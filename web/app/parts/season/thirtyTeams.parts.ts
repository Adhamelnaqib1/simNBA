import type { SeasonFile, SeasonTeam } from "@/lib/data/types";
import type { Outcome, SeasonAnswer } from "@/lib/results/types";
import type { SeasonState } from "@/lib/state/url";

// SAMPLE NUMBERS for the season page's test case with thirty teams: fifteen an East, fifteen a West,
// 82 games, and long names. The records and the win totals are made up; nothing here is model output.
// The first four names are the sample's own teams, so the built team of the test page still finds its
// franchise. The table answer is ordered as the file is, and the built row is the team it replaces.

const GAMES = 82;
const SEASONS = 2000;
/** Win totals either side of the average that the sample's simulated seasons spread over. */
const SPREAD = 5;
const FIRST_SEASON = "2025-26";

const TEAMS: readonly { readonly city: string; readonly name: string }[] = [
  { city: "Northfield", name: "Kestrels" },
  { city: "Bayport", name: "Lanterns" },
  { city: "Cold River", name: "Foxes" },
  { city: "Halvard", name: "Tides" },
  { city: "Atlanta", name: "Hawks" },
  { city: "Boston", name: "Celtics" },
  { city: "Brooklyn", name: "Nets" },
  { city: "Charlotte", name: "Hornets" },
  { city: "Chicago", name: "Bulls" },
  { city: "Cleveland", name: "Cavaliers" },
  { city: "Detroit", name: "Pistons" },
  { city: "Indiana", name: "Pacers" },
  { city: "Miami", name: "Heat" },
  { city: "Milwaukee", name: "Bucks" },
  { city: "New York", name: "Knicks" },
  { city: "Dallas", name: "Mavericks" },
  { city: "Denver", name: "Nuggets" },
  { city: "Golden State", name: "Warriors" },
  { city: "Houston", name: "Rockets" },
  { city: "Los Angeles", name: "Clippers" },
  { city: "Los Angeles", name: "Lakers" },
  { city: "Memphis", name: "Grizzlies" },
  { city: "Minnesota", name: "Timberwolves" },
  { city: "New Orleans", name: "Pelicans" },
  { city: "Oklahoma City", name: "Thunder" },
  { city: "Phoenix", name: "Suns" },
  { city: "Portland", name: "Trail Blazers" },
  { city: "Sacramento", name: "Kings" },
  { city: "San Antonio", name: "Spurs" },
  { city: "Utah", name: "Jazz" },
];

/** The sample wins of one team: a fixed spread of records, the same on every visit. */
function winsOf(index: number): number {
  return 30 + ((index * 7) % 35);
}

/** The thirty teams of the sample season, the first fifteen East and the rest West. */
function sampleTeams(): SeasonTeam[] {
  return TEAMS.map((team, index) => {
    const wins = winsOf(index);
    return {
      id: index + 1,
      abbr: team.name.slice(0, 3).toUpperCase(),
      city: team.city,
      name: team.name,
      pace: 98,
      roster: [],
      conf: index < TEAMS.length / 2 ? "East" : "West",
      record: { w: wins, l: GAMES - wins },
    };
  });
}

/** The thirty-team season file the test case reads for 2025-26. */
export function thirtyTeamFile(): SeasonFile {
  return { season: FIRST_SEASON, teams: sampleTeams(), games: [] };
}

/** One simulated win total's share of the seasons, as a weight that falls away from the average. */
function weight(wins: number, average: number): number {
  return Math.exp(-((wins - average) ** 2) / (2 * SPREAD ** 2));
}

/** The win totals of the built team: every total from 0 to the games, rounded to the seasons. */
function winCountsOf(average: number): { wins: number; seasons: number }[] {
  const totals = Array.from({ length: GAMES + 1 }, (_, wins) => ({ wins, weight: weight(wins, average) }));
  const sum = totals.reduce((acc, total) => acc + total.weight, 0);
  const counts = totals.map((total) => ({ wins: total.wins, seasons: Math.round((SEASONS * total.weight) / sum) }));
  const mode = counts.reduce((best, count) => (count.seasons > best.seasons ? count : best));
  const left = SEASONS - counts.reduce((acc, count) => acc + count.seasons, 0);
  mode.seasons += left;
  return counts.filter((count) => count.seasons > 0);
}

/** The sample season answer for the thirty teams, with the built team at the replaced team's place. */
export function thirtyTeamAnswer(state: SeasonState): Outcome<SeasonAnswer> {
  const teams = sampleTeams();
  const replaced = teams.some((team) => team.id === state.replaces) ? state.replaces : teams[0]?.id;
  const table = teams.map((team) => {
    const mean = winsOf(team.id - 1) + 0.4;
    return {
      teamId: team.id,
      conf: team.conf,
      wins: { point: mean, lo: mean - SPREAD * 2, hi: mean + SPREAD * 2 },
      record: team.record,
      built: team.id === replaced,
    };
  });
  const built = table.find((row) => row.built);
  if (built === undefined) throw new RangeError("The sample has no team to build.");
  const average = built.wins.point;
  return {
    ok: true,
    value: {
      tiers: ["pbp", "rotation"],
      wins: { point: average, lo: average - SPREAD * 2, hi: average + SPREAD * 2 },
      games: GAMES,
      winCounts: winCountsOf(average),
      place: { average: 7.5, first: 0.1, topEight: 0.6 },
      table,
      seasons: SEASONS,
      seed: state.seed,
      unrated: [],
    },
  };
}
