import { describe, expect, it } from "vitest";

import { loadSeasonStart } from "@/components/pages/season/seasonStart";
import { standingsOf, winBars } from "@/components/pages/season/seasonTable";
import {
  MAX_SEED,
  answerKey,
  defaultReplaces,
  isStale,
  nextSeed,
  otherUnrated,
  replacesFor,
  subjectKey,
} from "@/components/pages/season/seasonRules";
import { averageX, axisStep } from "@/components/pages/season/seasonTable";
import {
  resultTitle,
  seasonNote,
  standingName,
  testParagraph,
  unratedOpponentsLine,
  ratingsSentence,
  gamesLine,
  minutesLines,
  realRecordLine,
  placeLines,
  seedLine,
  singleGameLine,
  unratedLine,
  usuallyBetween,
} from "@/components/pages/season/seasonWords";
import { loadTeamFiles } from "@/components/pages/team/teamFiles";
import type { SeasonFile, SeasonIndex, SeasonTeam } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { SeasonAnswer } from "@/lib/results/types";
import type { SeasonState } from "@/lib/state/url";
import { sampleSource } from "@/tests/fixtures/sampleSource";

/** No sentence the page shows may use a dash that is not a hyphen. */
function expectPlain(text: string): void {
  expect(text).not.toMatch(/[\u2012-\u2015]/);
}

/** The rating sentence the test paragraph ends with: the page's ratings run past the test's last season. */
const RATINGS = "The test's ratings stopped at 2023-24; the page's also cover 2024-25 and 2025-26.";

const SLOTS = [
  { playerId: 1, minutes: 30 },
  { playerId: 2, minutes: 18 },
];

function state(overrides: Partial<SeasonState> = {}): SeasonState {
  return {
    team: 1,
    season: "2012-13",
    slots: SLOTS,
    floor: [1],
    in: "2012-13",
    replaces: 2,
    seed: 42,
    ...overrides,
  };
}

function team(id: number, city: string, name: string, record: SeasonTeam["record"] = null): SeasonTeam {
  return { id, abbr: city.slice(0, 3).toUpperCase(), city, name, pace: 98, roster: [], conf: id % 2 === 1 ? "East" : "West", record };
}

describe("season state keys and staleness", () => {
  it("names the team, years and replaced team, and not the floor or seed", () => {
    expect(subjectKey(state())).toBe("1|2012-13|2012-13|2");
    expect(subjectKey(state({ replaces: 3 }))).not.toBe(subjectKey(state()));
    expect(subjectKey(state({ in: "2011-12" }))).not.toBe(subjectKey(state()));
    expect(subjectKey(state({ team: 4 }))).not.toBe(subjectKey(state()));
  });

  it("is not stale when only the floor moved", () => {
    const played = state();
    expect(isStale(played, state({ floor: [2] }))).toBe(false);
  });

  it("is stale when the minutes change or the seed changes", () => {
    const played = state();
    expect(isStale(played, state({ slots: [{ playerId: 1, minutes: 32 }, { playerId: 2, minutes: 16 }] }))).toBe(true);
    expect(isStale(played, state({ seed: 43 }))).toBe(true);
  });

  it("is not stale with no result, and the answer key ignores the floor", () => {
    expect(isStale(null, state())).toBe(false);
    expect(answerKey(state({ floor: [1, 2] }))).toBe(answerKey(state({ floor: [] })));
  });
});

describe("the replaced team", () => {
  const teams = [team(7, "Boston", "Celtics"), team(2, "Miami", "Heat"), team(9, "Dallas", "Mavericks")];

  it("is the built franchise when that franchise played the season, else the first team", () => {
    expect(defaultReplaces(2, teams)).toBe(2);
    expect(defaultReplaces(5, teams)).toBe(7);
    expect(defaultReplaces(null, teams)).toBe(7);
  });

  it("keeps the same franchise on a year it played, with no sentence", () => {
    expect(replacesFor({ id: 2, name: "Miami Heat" }, "2012-13", teams)).toEqual({ replaces: 2, sentence: null });
  });

  it("falls back to the year's first team and says so in one sentence", () => {
    const result = replacesFor({ id: 4, name: "Seattle SuperSonics" }, "2012-13", teams);
    expect(result.replaces).toBe(7);
    expect(result.sentence).toBe("Seattle SuperSonics did not play in 2012-13, so Boston Celtics is the team it replaces.");
    expectPlain(result.sentence ?? "");
  });

  it("names a link's team the page does not know, and keeps no sentence when the link named none", () => {
    expect(replacesFor({ id: 4, name: "The team in the link" }, "2012-13", teams).sentence).toBe(
      "The team in the link did not play in 2012-13, so Boston Celtics is the team it replaces.",
    );
    expect(replacesFor({ id: null, name: "" }, "2012-13", teams)).toEqual({ replaces: 7, sentence: null });
  });
});

describe("season words", () => {
  it("writes the usual range in whole wins", () => {
    expect(usuallyBetween({ point: 48.27, lo: 42.6, hi: 53.4 })).toBe(
      "Usually between 43 and 53 wins if the season is played again.",
    );
  });

  it("writes the number of games", () => {
    expect(gamesLine(82)).toBe("Plays 82 regular-season games.");
  });

  it("gives the replaced team's real record, or says the season is not over", () => {
    expect(realRecordLine("Miami", { w: 66, l: 16 })).toBe("Miami really won 66 and lost 16.");
    expect(realRecordLine("Miami", null)).toBe("The season is not over, so Miami has no real record yet.");
  });

  it("says the average place and the shares, with no playoffs and the top-eight rule", () => {
    const lines = placeLines("East", { average: 3.44, first: 0.123, topEight: 0.64 });
    expect(lines).toEqual([
      "Average place in the East: 3.4, where 1 is first.",
      "Finishes first in 12% of seasons.",
      "Makes the top eight in 64% of seasons.",
      "No playoffs are played. In years with a play-in, the top eight is not a playoff place.",
    ]);
    expect(placeLines("West", { average: 1, first: 0, topEight: 1 })[1]).toBe("Finishes first in 0% of seasons.");
    for (const line of lines) expectPlain(line);
  });

  it("says the test's miss, the baseline, the count inside the range and that it used real minutes", () => {
    const test: SeasonIndex["test"] = {
      rmse: 3.1,
      baselineRmse: 3.4,
      z: 1.2,
      verdict: "ties",
      n: 60,
      held: 37,
      heldout: "Test seasons 2024-25 and 2025-26",
    };
    const paragraph = testParagraph(test, RATINGS);
    expect(paragraph).toBe(
      "Test seasons 2024-25 and 2025-26: the typical miss was 3.1 wins, against 3.4 for last season's win share, so it did about as well as that baseline. 37 of 60 real win totals (62%) were inside the range, which aims at 95%. The test used the real minutes of those seasons, so it is not a forecast made before a season. These two seasons were scored twice: the second time after the ratings were refitted from 1996-97, with the same method. The test's ratings stopped at 2023-24; the page's also cover 2024-25 and 2025-26.",
    );
    expectPlain(paragraph);
  });

  it("uses the verdict's words for beating or losing to the baseline", () => {
    const base: SeasonIndex["test"] = { rmse: 2.5, baselineRmse: 3.4, z: -2.6, verdict: "beats", n: 60, held: 50, heldout: "x" };
    expect(testParagraph(base, RATINGS)).toContain("so it did better than that baseline");
    expect(testParagraph({ ...base, verdict: "loses" }, RATINGS)).toContain("so it did worse than that baseline");
  });

  it("says the season's single game is a simpler model than the Simulator's, so the same game's chance can differ", () => {
    expect(singleGameLine()).toBe(
      "Each game uses a simpler model than the Simulator, so the chance of the same game can differ between the two pages.",
    );
  });

  it("names the built team's unrated players as counted as 0, five by name and the rest counted", () => {
    expect(unratedLine([])).toBeNull();
    expect(unratedLine(["A. One"])).toBe("No rating, so counted as 0, which is below the average player on the floor: A. One.");
    expect(unratedLine(["A", "B", "C", "D", "E", "F", "G"])).toBe(
      "No rating, so counted as 0, which is below the average player on the floor: A, B, C, D, E and 2 more.",
    );
  });

  it("says the minutes are only those so far in a season in progress, and the real minutes otherwise", () => {
    expect(minutesLines("2026-27", "2026-27", "2026-27", 82, true)).toEqual([
      "For 2026-27 the minutes are only those so far. All 82 games are played from the first one, and results so far do not count.",
    ]);
    expect(minutesLines("2012-13", "2012-13", "2026-27", 82, true)).toEqual([
      "Every other team plays with the minutes its players really had in the season it plays. Your team plays with the minutes shown above.",
    ]);
    expect(minutesLines("2012-13", "2026-27", "2026-27", 82, true)).toEqual([
      "Every other team plays with the minutes its players really had in the season it plays. Your team plays with the minutes shown above. Your team's minutes are only those so far in 2026-27.",
    ]);
  });

  it("does not say a built team's minutes are only those so far once the team is edited", () => {
    expect(minutesLines("2012-13", "2026-27", "2026-27", 82, false)).toEqual([
      "Every other team plays with the minutes its players really had in the season it plays. Your team plays with the minutes shown above.",
    ]);
  });

  it("says only the other teams' minutes are those so far once a team of the season in progress is edited", () => {
    const lines = minutesLines("2026-27", "2026-27", "2026-27", 82, false);
    expect(lines).toEqual([
      "For 2026-27 the other teams' minutes are only those so far. All 82 games are played from the first one, and results so far do not count. Your team plays with the minutes shown above.",
    ]);
    for (const line of lines) expectPlain(line);
  });

  it("says only the other teams' minutes are those so far for a team of another year, edited or not", () => {
    for (const real of [true, false]) {
      expect(minutesLines("2026-27", "2012-13", "2026-27", 82, real)).toEqual([
        "For 2026-27 the other teams' minutes are only those so far. All 82 games are played from the first one, and results so far do not count. Your team plays with the minutes shown above.",
      ]);
    }
  });

  it("says what the page's roster and minutes are, one rating for all his years, and nothing about today's league", () => {
    expect(seasonNote("2026-27", "2026-27", "2026-12-26", true)).toBe("Rosters of 26 December 2026, minutes so far this season.");
    expect(seasonNote("2012-13", "2026-27", "2026-12-26", true)).toBe(
      "The roster and minutes are those of 2012-13; one rating per player for all his years.",
    );
  });

  it("does not say the roster is a real one once the built team is edited, and names where it started", () => {
    expect(seasonNote("2012-13", "2026-27", "2026-12-26", false)).toBe(
      "Started from the 2012-13 roster; one rating per player for all his years.",
    );
    expect(seasonNote("2026-27", "2026-27", "2026-12-26", false)).toBe(
      "Started from the rosters of 26 December 2026; one rating per player for all his years.",
    );
  });

  it("says how many players on the other teams are counted as 0, in one line, and nothing when there are none", () => {
    expect(unratedOpponentsLine(0, "2012-13")).toBeNull();
    expect(unratedOpponentsLine(1, "2012-13")).toBe("1 player on the other teams in 2012-13 has no rating and is counted as 0, which is below the average player on the floor.");
    expect(unratedOpponentsLine(61, "2012-13")).toBe("61 players on the other teams in 2012-13 have no rating and are counted as 0, which is below the average player on the floor.");
  });

  it("says the built team's conference in the place sentences", () => {
    expect(placeLines("West", { average: 4, first: 0.1, topEight: 0.5 })[0]).toBe("Average place in the West: 4.0, where 1 is first.");
  });

  it("gives the seed in words", () => {
    expect(seedLine(42)).toBe("Seed 42: the same choices give the same seasons.");
  });
});

function answer(overrides: Partial<SeasonAnswer> = {}): SeasonAnswer {
  return {
    tiers: ["pbp", "rotation"],
    wins: { point: 50.2, lo: 44.1, hi: 56.3 },
    games: 4,
    winCounts: [
      { wins: 1, seasons: 100 },
      { wins: 3, seasons: 900 },
      { wins: 4, seasons: 1000 },
    ],
    place: { average: 2, first: 0.2, topEight: 0.9 },
    table: [
      { teamId: 2, conf: "East", wins: { point: 52, lo: 45, hi: 57 }, record: { w: 66, l: 16 }, built: true },
      { teamId: 1, conf: "East", wins: { point: 40, lo: 33, hi: 47 }, record: { w: 30, l: 52 }, built: false },
      { teamId: 3, conf: "West", wins: { point: 47.5, lo: 40, hi: 55 }, record: null, built: false },
      { teamId: 2, conf: "West", wins: { point: 33.25, lo: 27, hi: 39 }, record: { w: 20, l: 62 }, built: false },
    ],
    seasons: 2000,
    seed: 42,
    unrated: [],
    ...overrides,
  };
}

/** The season's teams in the order of the table: the built row is the Heat, which it replaces. */
const SEASON_TEAMS: readonly SeasonTeam[] = [
  team(2, "Miami", "Heat", { w: 66, l: 16 }),
  team(1, "Seattle", "SuperSonics", { w: 30, l: 52 }),
  team(3, "Golden State", "Warriors", null),
  team(2, "Sacramento", "Kings", { w: 20, l: 62 }),
];

describe("standings", () => {
  const rows = standingsOf(answer(), SEASON_TEAMS, "Miami Heat");

  it("splits the teams by conference and sorts them by average wins", () => {
    expect(rows.East.map((row) => row.name)).toEqual(["Miami Heat", "Seattle SuperSonics"]);
    expect(rows.West.map((row) => row.name)).toEqual(["Golden State Warriors", "Sacramento Kings"]);
  });

  it("keeps two rows with the same team id apart, and marks the built one in words", () => {
    const [built] = rows.East;
    expect(built?.built).toBe(true);
    expect(built?.tag).toBe("Your team, in place of Miami Heat");
    expect(rows.East[1]?.built).toBe(false);
    expect(rows.East[1]?.tag).toBe("");
    const keys = [...rows.East, ...rows.West].map((row) => row.key);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("writes averages to one decimal and ranges and records in whole numbers", () => {
    const [built] = rows.East;
    expect(built?.average).toBe("52.0");
    expect(built?.range).toBe("45 to 57");
    expect(built?.record).toBe("66-16");
    expect(rows.West[0]?.record).toBe("Not over");
    expect(rows.West[1]?.average).toBe("33.3");
  });

  it("is stale when the team changes, as it is when the minutes change", () => {
    expect(isStale({ ...state(), team: 1 }, { ...state(), team: 3 })).toBe(true);
  });

  it("refuses a table that does not match the season's teams", () => {
    expect(() => standingsOf(answer(), SEASON_TEAMS.slice(0, 2), "x")).toThrow(RangeError);
  });
});

describe("the next seed and the rating sentence", () => {
  it("moves the seed on by one, and wraps the largest seed to 0", () => {
    expect(nextSeed(42)).toBe(43);
    expect(nextSeed(MAX_SEED)).toBe(0);
  });

  it("says where the page's ratings go past the test's, in seasons", () => {
    expect(ratingsSentence("2023-24", "2025-26", ["2026-27", "2025-26", "2024-25", "2023-24", "2022-23"])).toBe(
      "The test's ratings stopped at 2023-24; the page's also cover 2024-25 and 2025-26.",
    );
  });

  it("counts the other teams' players without an offence rating, each player once", () => {
    const players = new Map([
      [1, { o: 1 }],
      [2, { o: null }],
      [3, { o: null }],
    ]);
    const teams = [
      { ...team(1, "A", "One"), roster: [{ playerId: 1, minutes: 10 }, { playerId: 9, minutes: 5 }] },
      { ...team(2, "B", "Two"), roster: [{ playerId: 2, minutes: 10 }, { playerId: 2, minutes: 4 }] },
      { ...team(3, "C", "Three"), roster: [{ playerId: 3, minutes: 9 }] },
    ];
    expect(otherUnrated(teams, 3, players)).toBe(2);
  });

  it("counts only the other teams' unrated players who have minutes, as the engine does", () => {
    const players = new Map([
      [2, { o: null }],
      [3, { o: null }],
    ]);
    const teams = [
      { ...team(1, "A", "One"), roster: [{ playerId: 9, minutes: 0 }] },
      { ...team(2, "B", "Two"), roster: [{ playerId: 2, minutes: 0 }, { playerId: 3, minutes: 6 }] },
      { ...team(3, "C", "Three"), roster: [{ playerId: 8, minutes: 9 }] },
    ];
    expect(otherUnrated(teams, 3, players)).toBe(1);
  });
});

describe("the chart's marks", () => {
  it("places the average between the centres of the bars it falls among", () => {
    expect(averageX(51.4, 30, 10)).toBeCloseTo((21.4 + 0.5) * 10, 6);
  });

  it("labels at least two win totals on a narrow distribution", () => {
    const narrow = [45, 46, 47, 48, 49, 50].map((wins) => ({ wins, seasons: 1 }));
    expect(axisStep(narrow)).toBe(5);
    const wide = Array.from({ length: 83 }, (_, wins) => ({ wins, seasons: 1 }));
    expect(axisStep(wide)).toBe(10);
  });
});

describe("win counts", () => {
  it("gives the win totals from the lowest to the highest simulated, with one total of room each side", () => {
    const bars = winBars(answer({ games: 8, winCounts: [{ wins: 3, seasons: 10 }, { wins: 5, seasons: 20 }] }));
    expect(bars).toEqual([
      { wins: 2, seasons: 0 },
      { wins: 3, seasons: 10 },
      { wins: 4, seasons: 0 },
      { wins: 5, seasons: 20 },
      { wins: 6, seasons: 0 },
    ]);
  });

  it("keeps the room inside 0 and the games", () => {
    expect(winBars(answer()).map((bar) => bar.wins)).toEqual([0, 1, 2, 3, 4]);
    expect(winBars(answer({ games: 8, winCounts: [{ wins: 0, seasons: 5 }] })).map((bar) => bar.wins)).toEqual([0, 1]);
  });

  it("has no bars when no season was simulated", () => {
    expect(winBars(answer({ winCounts: [] }))).toEqual([]);
  });
});

describe("the result's names", () => {
  it("titles the result with the built team's season when it differs from the season played", () => {
    expect(resultTitle("Miami", "2012-13", "2025-26")).toBe("Miami 2012-13 in the 2025-26 season");
    expect(resultTitle("Miami", "2025-26", "2025-26")).toBe("Miami in the 2025-26 season");
  });

  it("names a standings row by the city and the built season", () => {
    expect(standingName("Miami", "2012-13")).toBe("Miami 2012-13");
  });
});

describe("where the page starts", () => {
  const EMPTY: SeasonState = { team: null, season: null, slots: [], floor: [], in: null, replaces: null, seed: 42 };

  /** The sample source with one team missing from one season file, as a season the team did not play would be. */
  function sourceWithout(season: string, teamId: number): PageSource {
    const base = sampleSource();
    const loadSeason = async (name: string): Promise<SeasonFile> => {
      const file = await base.data.loadSeason(name);
      return name === season ? { ...file, teams: file.teams.filter((t) => t.id !== teamId) } : file;
    };
    return { ...base, data: { ...base.data, loadSeason } };
  }

  it("opens the first visit's team in its own season, with its own franchise replaced", async () => {
    const source = sampleSource();
    const files = await loadTeamFiles(source);
    const start = await loadSeasonStart(source, files, EMPTY);
    expect(start?.playing).toBe("2025-26");
    expect(start?.file.season).toBe("2025-26");
    expect(start?.replaces).toBe(start?.opening.roster.team);
    expect(start?.dropped).toEqual([]);
  });

  it("keeps a linked season and the team it replaces when that team played it", async () => {
    const source = sampleSource();
    const files = await loadTeamFiles(source);
    const start = await loadSeasonStart(source, files, {
      ...EMPTY,
      team: 1,
      season: "2012-13",
      in: "2012-13",
      replaces: 2,
    });
    expect(start?.playing).toBe("2012-13");
    expect(start?.replaces).toBe(2);
    expect(start?.dropped).toEqual([]);
  });

  it("says what was dropped when the replaced team did not play the linked season", async () => {
    const source = sourceWithout("2012-13", 2);
    const files = await loadTeamFiles(source);
    const start = await loadSeasonStart(source, files, { ...EMPTY, team: 1, season: "2012-13", in: "2012-13", replaces: 2 });
    expect(start?.replaces).toBe(1);
    expect(start?.dropped).toEqual([
      "Bayport Lanterns did not play in 2012-13, so Northfield Kestrels is the team it replaces.",
    ]);
  });

  it("says what was dropped when the built team did not play its linked season", async () => {
    const source = sourceWithout("2012-13", 1);
    const files = await loadTeamFiles(source);
    const start = await loadSeasonStart(source, files, { ...EMPTY, team: 1, season: "2012-13", in: "2012-13", replaces: 2 });
    expect(start?.dropped.length).toBe(1);
    expect(start?.dropped[0]).toContain("Northfield Kestrels did not play in 2012-13");
  });
});
