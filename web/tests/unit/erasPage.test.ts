import { describe, expect, it } from "vitest";

import {
  EXAMPLE_FROM_SEASON,
  EXAMPLE_PLAYER_ID,
  eraExample,
  fitExample,
  opensWithExample,
} from "@/components/pages/eras/example";
import type { FieldFile, Player, Slot, TeamsFile } from "@/lib/data/types";
import type { Decoded, EraState } from "@/lib/state/url";

import {
  type EraBand,
  type PlacedLabel,
  STAT_ROWS,
  eraCaption,
  headNote,
  headTitle,
  minutesNote,
  placeEraLabels,
  seasonsEndSentence,
  defaultsFor,
  eraBands,
  ESTIMATE_MARK,
  TOP_END_MARK,
  marksFor,
  pickerDetails,
  rowMarks,
  chosenLabels,
  nextTarget,
  placeLabels,
  playerSpan,
  RANGE_MINUTES_NOTE,
  rangeScale,
  seasonHelp,
  statName,
  swapAllowed,
} from "@/components/pages/eras/eraLogic";
import {
  fitDomain,
  fitLead,
  fitValue,
  fitVerdict,
  fitPickerDetail,
  fitPickerPlayers,
  keepsFitAnswer,
  rangeReading,
  latestValue,
} from "@/components/pages/eras/fitLogic";
import {
  coverageWords,
  countSentence,
  groupByTool,
  gridCaption,
  learnedPullSentence,
  scorePair,
  shrinkErrorSentence,
  shrinkSimulatorSentence,
  splitEraTests,
  groupTitle,
  tallies,
  usageMissingSentence,
  verdictWord,
} from "@/components/pages/eras/testedLogic";
import { readFileSync } from "node:fs";

import type { EraIndex, EraPlayer, Meta, TestResult } from "@/lib/data/types";

const SEASONS = ["1995-96", "2010-11", "2023-24"];

const INDEX = {
  seasons: SEASONS,
  eras: [
    { id: 0, first: "1995-96", last: "1995-96", label: "Early" },
    { id: 1, first: "2010-11", last: "2023-24", label: "Late" },
  ],
} as unknown as EraIndex;

const PLAYER: EraPlayer = { id: 1001, name: "Marlo Quill", seasons: [0, 1, 2] };
const SHORT: EraPlayer = { id: 1002, name: "Dane Delacroix", seasons: [0, 1] };

function test(overrides: Partial<TestResult>): TestResult {
  return {
    key: "k",
    pages: ["eras"],
    stat: "fg3a",
    model: "Era translation",
    target: "3-point attempts",
    baseline: "Rank matching",
    metric: "Mean squared error",
    modelScore: 4.1,
    baselineScore: 3.6,
    z: -2.5,
    verdict: "loses",
    n: 300,
    heldout: "1995-96 to 2023-24",
    ...overrides,
  };
}

describe("era heading", () => {
  it("names the target season, the one the numbers are moved to", () => {
    expect(headTitle("Marlo Quill", "2023-24", "1995-96", false)).toBe("Marlo Quill in 1995-96");
    expect(headTitle(null, null, null, false)).toBe("Move a player to another season");
    expect(headTitle("Marlo Quill", "2023-24", "1995-96", true)).toBe(
      "Move a player to another season",
    );
  });

  it("says which season moved to which league once everything is chosen", () => {
    expect(headNote("2023-24", "1995-96")).toBe(
      "The 2023-24 season, moved to the 1995-96 league. Per game.",
    );
    expect(headNote(null, null)).toBe(
      "Per game. The same season, moved to another year's league.",
    );
  });
});

describe("the Era machine's minutes note", () => {
  it("says the numbers are per game at the minutes played, rounded to one decimal", () => {
    expect(minutesNote(2420 / 74)).toBe(
      "Per game, at 32.7 minutes a game in both seasons: the real minutes of the season played.",
    );
  });

  it("says the range does not cover a change in minutes", () => {
    expect(RANGE_MINUTES_NOTE).toBe("It does not cover a change in minutes.");
  });

  it("never says per 36 or uses he or his", () => {
    const text = `${minutesNote(32.7)} ${RANGE_MINUTES_NOTE}`;
    expect(text).not.toMatch(/36|\bhe\b|\bhis\b/i);
  });
});

describe("the Era machine's last season", () => {
  it("says its seasons end before the other tools' season, both read from the files", () => {
    expect(seasonsEndSentence(INDEX, "2025-26")).toBe(
      "The Era machine's seasons end at 2023-24. The other tools use seasons to 2025-26.",
    );
  });

  it("says nothing when the Era machine ends on the same season as the other tools", () => {
    expect(seasonsEndSentence(INDEX, "2023-24")).toBeNull();
  });
});

describe("era defaults", () => {
  it("moves the target to the oldest season when the newest is the season played", () => {
    expect(defaultsFor(PLAYER, INDEX)).toEqual({ from: 2, to: 0 });
  });

  it("keeps the newest season as the target when the player did not play in it", () => {
    expect(defaultsFor(SHORT, INDEX)).toEqual({ from: 1, to: 2 });
  });

  it("allows a swap only when the player has a record in the target season", () => {
    expect(swapAllowed(PLAYER, 0, 2)).toBe(true);
    expect(swapAllowed(SHORT, 0, 2)).toBe(false);
  });

  it("describes the player's span with the first and last season played", () => {
    expect(playerSpan(PLAYER, INDEX)).toBe("1995-96 to 2023-24");
    expect(playerSpan(SHORT, INDEX)).toBe("1995-96 to 2010-11");
  });

  it("gives one season, not a range from a season to itself, for a player with one season", () => {
    expect(playerSpan({ ...SHORT, seasons: [1] }, INDEX)).toBe("2010-11");
  });
});

describe("a group of results is titled by the tools its rows show", () => {
  it("names every tool the group's rows show, in the order they first appear", () => {
    const groups = groupByTool([
      test({ key: "a", pages: ["team", "swap", "trade"] }),
      test({ key: "b", pages: ["team"] }),
    ]);
    expect(groups.map(groupTitle)).toEqual(["Team builder, Player swap and Trade lab"]);
  });

  it("names one tool alone, and the results shown nowhere else", () => {
    const groups = groupByTool([
      test({ key: "a", pages: ["eras"] }),
      test({ key: "b", pages: [] }),
    ]);
    expect(groups.map(groupTitle)).toEqual(["Era machine", "Shown only here"]);
  });
});

describe("the Era machine picker tells two players of one name and span apart", () => {
  // Two real players in the era data: George Johnson, 6 and 5 seasons; Tony Mitchell, 1 each.
  const index = { seasons: ["1980-81", "1981-82", "1982-83", "1983-84", "1984-85", "1985-86"] };
  const players = [
    { id: 77149, name: "George Johnson", seasons: [0, 1, 2, 4, 5] },
    { id: 77148, name: "George Johnson", seasons: [0, 1, 2, 3, 4, 5] },
    { id: 9, name: "Ann Lee", seasons: [0, 1] },
    { id: 4, name: "Tony Mitchell", seasons: [2] },
    { id: 5, name: "Tony Mitchell", seasons: [2] },
  ];

  it("adds the number of seasons when a name and span are shared with different counts", () => {
    const details = pickerDetails(players, index.seasons);
    expect(details.get(77148)).toBe("1980-81 to 1985-86, 6 seasons");
    expect(details.get(77149)).toBe("1980-81 to 1985-86, 5 seasons");
  });

  it("says first or second of two, in file order, when the counts are equal too", () => {
    const details = pickerDetails(players, index.seasons);
    expect(details.get(4)).toBe("1982-83, first of two");
    expect(details.get(5)).toBe("1982-83, second of two");
  });

  it("shows the span alone for a name that is not shared", () => {
    expect(pickerDetails(players, index.seasons).get(9)).toBe("1980-81 to 1981-82");
  });
});

describe("the system fit picker tells two players of one name apart", () => {
  // Mike James is in the real player file twice: both guards, last played in different seasons.
  const player = (id: number, lastSeason: string): Player =>
    ({ id, name: "Mike James", pos: "G", lastSeason, teams: [], draw: id }) as unknown as Player;

  it("gives each a line with its last season, so the two rows read differently", () => {
    const first = fitPickerDetail(player(1, "2013-14"), true);
    const second = fitPickerDetail(player(2, "2020-21"), true);
    expect(first).toBe("G, last played 2013-14");
    expect(second).toBe("G, last played 2020-21");
  });
});

describe("the system fit picker offers the players with fit data", () => {
  const players = [{ id: 1 }, { id: 2 }, { id: 3 }];
  it("offers every player until the fit data has loaded, and when it failed", () => {
    expect(fitPickerPlayers(players, null)).toEqual(players);
  });

  it("offers only the players the fit data has, once it has loaded", () => {
    expect(fitPickerPlayers(players, { players: [{ playerId: 3 }, { playerId: 1 }] })).toEqual([
      { id: 1 },
      { id: 3 },
    ]);
  });
});

describe("the latest answer decides what the test note is about", () => {
  it("is the ready value, or the last good one while a new one loads, whatever its team", () => {
    expect(latestValue({ status: "ready", value: "new" })).toBe("new");
    const otherTeam = { status: "working", previous: { key: "p=1&t=9", value: "old" } } as const;
    expect(latestValue(otherTeam)).toBe("old");
  });

  it("is nothing before the first answer, on an idle page, a problem or a failure", () => {
    const retry = (): void => undefined;
    expect(latestValue({ status: "idle" })).toBeNull();
    expect(latestValue({ status: "working", previous: null })).toBeNull();
    expect(latestValue({ status: "problem", problem: { kind: "no_player_data", playerId: 1 } })).toBeNull();
    expect(latestValue({ status: "failed", cause: new Error("no"), retry })).toBeNull();
  });
});

describe("season strip", () => {
  it("shows the league eras as years, not as names", () => {
    expect(eraBands(INDEX)).toEqual([
      { first: 0, last: 0, text: "1995-96" },
      { first: 1, last: 2, text: "2010-11 to 2023-24" },
    ]);
  });

  it("moves the target with arrows, Home and End, and ignores other keys", () => {
    expect(nextTarget(1, "ArrowRight", 3)).toBe(2);
    expect(nextTarget(2, "ArrowRight", 3)).toBe(2);
    expect(nextTarget(0, "ArrowLeft", 3)).toBe(0);
    expect(nextTarget(1, "Home", 3)).toBe(0);
    expect(nextTarget(1, "End", 3)).toBe(2);
    expect(nextTarget(1, "a", 3)).toBeNull();
    expect(nextTarget(1, "ArrowRight", 3, true)).toBeNull();
    expect(nextTarget(1, "Home", 3, true)).toBeNull();
  });

  it("places labels, moving a clashing one to a second row", () => {
    const placed = placeLabels(
      [
        { index: 1, text: "2010-11", priority: 2 },
        { index: 2, text: "2023-24", priority: 2 },
      ],
      (index) => index * 20,
      60,
      (text) => text.length * 7,
    );
    expect(placed.map((p) => p.row)).toEqual([0, 1]);
  });

  it("places chosen labels before the ends and drops an end that fits on no row", () => {
    const placed = placeLabels(
      [
        { index: 0, text: "1995-96", priority: 2 },
        { index: 1, text: "2010-11", priority: 1 },
        { index: 2, text: "2023-24", priority: 1 },
      ],
      (index) => index * 20,
      200,
      (text) => text.length * 7,
    );
    // The two chosen labels take the two rows; the end label at index 0 overlaps both and is
    // dropped rather than drawn over them.
    expect(placed.map((p) => [p.text, p.row])).toEqual([
      ["2010-11", 0],
      ["2023-24", 1],
    ]);
  });

  it("explains the missing first season only when the index starts after 1979-80", () => {
    expect(seasonHelp(SEASONS)).toBe("");
    expect(seasonHelp(["1980-81", "1981-82"])).toContain("1979-80");
    expect(seasonHelp(["1980-81", "1981-82"])).toContain("pace");
  });
});

describe("season strip at the real size", () => {
  // The real index: 44 seasons, 1980-81 to 2023-24, in the five eras of data/processed.
  const SEASON_COUNT = 44;
  const seasonText = (year: number): string => `${year}-${String((year + 1) % 100).padStart(2, "0")}`;
  const seasons = Array.from({ length: SEASON_COUNT }, (_, i) => seasonText(1980 + i));
  const bandsFrom = (sizes: number[]): EraBand[] =>
    sizes.reduce<EraBand[]>((list, size) => {
      const first = list.length === 0 ? 0 : (list[list.length - 1]?.last ?? -1) + 1;
      const last = first + size - 1;
      const text = size === 1 ? (seasons[first] ?? "") : `${seasons[first]} to ${seasons[last]}`;
      return [...list, { first, last, text }];
    }, []);
  const REAL_ERAS = bandsFrom([9, 5, 12, 10, 8]);
  const TEN_ERAS = bandsFrom([5, 5, 4, 4, 4, 4, 4, 4, 5, 5]);
  const width = (text: string): number => text.length * 7 + 8;

  /** Labels on the same row must not overlap, and every label must sit inside the strip. */
  function assertClear(placed: PlacedLabel[], strip: number): void {
    for (const label of placed) {
      expect(label.left).toBeGreaterThanOrEqual(0);
      expect(label.left + width(label.text)).toBeLessThanOrEqual(strip);
    }
    for (const a of placed) {
      for (const b of placed) {
        if (a === b || a.row !== b.row) continue;
        const clear = a.left + width(a.text) <= b.left || b.left + width(b.text) <= a.left;
        expect(clear).toBe(true);
      }
    }
  }

  it("keeps the real era labels clear at every width, and shows more of them as the strip widens", () => {
    const shown = [288, 360, 768, 1000, 1200].map((strip) => {
      const placed = placeEraLabels(REAL_ERAS, SEASON_COUNT, strip, width);
      assertClear(placed, strip);
      return placed.length;
    });
    expect(shown).toEqual([...shown].sort((a, b) => a - b));
    expect(shown[shown.length - 1]).toBe(REAL_ERAS.length);
  });

  it("drops a label that is wider than its own era, even when nothing else clashes", () => {
    // 1989-90 to 1993-94 is five seasons: at 288 px that is about 33 px, too narrow for its text.
    const placed = placeEraLabels(REAL_ERAS, SEASON_COUNT, 288, width);
    expect(placed.some((label) => label.text === REAL_ERAS[1]?.text)).toBe(false);
  });

  it("still keeps every label clear when there are ten eras", () => {
    for (const strip of [360, 768, 1000]) {
      assertClear(placeEraLabels(TEN_ERAS, SEASON_COUNT, strip, width), strip);
    }
  });

  it("keeps the chosen seasons clear of each other on two rows, with 44 seasons", () => {
    const strip = 288;
    const labels = [
      { index: 40, text: seasons[40] ?? "", priority: 1 },
      { index: 41, text: seasons[41] ?? "", priority: 1 },
      { index: 0, text: seasons[0] ?? "", priority: 2 },
      { index: 43, text: seasons[43] ?? "", priority: 2 },
    ];
    const placed = placeLabels(labels, (index) => ((index + 0.5) / SEASON_COUNT) * strip, strip, width);
    assertClear(placed, strip);
    expect(placed.some((label) => label.text === seasons[40])).toBe(true);
    expect(placed.some((label) => label.text === seasons[41])).toBe(true);
  });
});

describe("era table", () => {
  it("lists the stats in the order the page shows them", () => {
    expect(STAT_ROWS).toEqual([
      "pts",
      "fg3a",
      "fg3_pct",
      "fga",
      "fta",
      "oreb",
      "dreb",
      "ast",
      "stl",
      "blk",
      "tov",
      "pf",
    ]);
  });

  it("names every stat in words", () => {
    expect(statName("fg3_pct")).toBe("3-point percentage");
    expect(statName("pf")).toBe("Fouls");
  });

  it("runs percentages from 0% to 60% and counts from 0 past the larger end", () => {
    expect(rangeScale("fg3_pct", 0.3, 0.4).domain).toEqual([0, 0.6]);
    const counts = rangeScale("pts", 10, 20);
    expect(counts.domain[0]).toBe(0);
    expect(counts.domain[1]).toBeGreaterThan(20);
  });

  it("writes a losing comparison for the stat in words", () => {
    const tests = [
      test({}),
      test({ key: "other", stat: "pts", verdict: "loses" }),
      test({ key: "tie", verdict: "ties" }),
      test({ key: "page", pages: ["team"] }),
    ];
    expect(marksFor(tests, "fg3a")).toEqual(["Less accurate than rank matching in our tests"]);
    expect(marksFor(tests, "stl")).toEqual([]);
  });
});

describe("the 3-point percentage row says both numbers are estimates", () => {
  it("marks the rate row always, and before the top-end mark when both apply", () => {
    expect(rowMarks("fg3_pct", [], false)).toEqual([ESTIMATE_MARK]);
    expect(rowMarks("fg3_pct", [], true)).toEqual([ESTIMATE_MARK, TOP_END_MARK]);
  });

  it("says the top end is above every regular player's rate per minute that season, not every real season", () => {
    expect(TOP_END_MARK).toBe("The top end is above every regular player's rate per minute that season");
  });

  it("leaves the count rows unmarked when nothing else applies", () => {
    expect(rowMarks("fg3a", [], false)).toEqual([]);
  });

  it("puts the losing comparison after the estimate mark on the rate row", () => {
    const tests = [test({ key: "pct", stat: "fg3_pct", verdict: "loses" })];
    expect(rowMarks("fg3_pct", tests, false)).toEqual([
      ESTIMATE_MARK,
      "Less accurate than rank matching in our tests",
    ]);
  });
});

describe("system fit verdict", () => {
  // The rule everywhere (as tests[].z): positive means the model with team style is better.
  // The real export: difference -0.1066, z -2.712, and style really lost.
  it("says worse for the real export, where the z is -2.712", () => {
    expect(fitVerdict({ difference: -0.10660541, z: -2.7124325 })).toBe(
      "Worse by 0.107, 2.7 standard errors.",
    );
  });

  it("says better when the z is positive and clears 1.96", () => {
    expect(fitVerdict({ difference: 0.10660541, z: 2.7124325 })).toBe(
      "Better by 0.107, 2.7 standard errors.",
    );
  });

  it("says no clear difference for a z near zero", () => {
    expect(fitVerdict({ difference: 0.02, z: 1.2 })).toBe(
      "No clear difference: 0.020, 1.2 standard errors.",
    );
    expect(fitVerdict({ difference: -0.02, z: -1.2 })).toBe(
      "No clear difference: 0.020, 1.2 standard errors.",
    );
  });
});

describe("system fit lead and readings", () => {
  it("says the tool is not for picking players, and says why, by the sign of the test", () => {
    expect(fitLead({ difference: -0.10660541, z: -2.7124325 })).toBe(
      "Do not use this to pick players. Adding team style made predictions worse than leaving it out, so no other tool uses it.",
    );
    expect(fitLead({ difference: 0.01, z: 0.5 })).toBe(
      "Do not use this to pick players. Adding team style made no clear difference to predictions, so no other tool uses it.",
    );
    expect(fitLead({ difference: 0.10660541, z: 2.7124325 })).toBe(
      "Do not use this to pick players. Adding team style made predictions better, but no other tool uses it yet.",
    );
  });

  it("writes a factor as a change from no change, and 1 as no change", () => {
    expect(fitValue(1)).toBe("no change");
    expect(fitValue(1.04)).toBe("+4%");
    expect(fitValue(0.97)).toBe("\u22123%");
  });

  it("reads a shown end of no change as no change, so a near-zero end keeps the words", () => {
    expect(fitValue(0.996)).toBe("no change");
    expect(fitValue(1.004)).toBe("no change");
  });

  it("says no clear change by the numbers shown, so the words stand whenever a shown end is no change or the signs differ", () => {
    const pct = (p: number) => 1 + p / 100;
    const range = (lo: number, hi: number) => ({ point: 1, lo: pct(lo), hi: pct(hi) });
    // Shown to whole percent: -0.4 and +0.4 both read "no change", so the words stand for them.
    expect(rangeReading(range(-0.4, 3.2))).toBe("no clear change");
    expect(rangeReading(range(0.4, 3.2))).toBe("no clear change");
    expect(rangeReading(range(-3.2, -0.4))).toBe("no clear change");
    expect(rangeReading(range(0.6, 3.2))).toBeNull();
    expect(rangeReading(range(-3.2, -1.4))).toBeNull();
  });

  it("says no clear change when a range covers no change", () => {
    expect(rangeReading({ point: 1.02, lo: 0.99, hi: 1.05 })).toBe("no clear change");
    expect(rangeReading({ point: 1.06, lo: 1.02, hi: 1.1 })).toBeNull();
  });
});

describe("season strip labels and caption", () => {
  const seasons = ["2014-15", "2019-20", "2023-24"];
  const wide = (text: string) => text.length * 7 + 8;

  it("draws one label for two chosen seasons whose labels would touch", () => {
    expect(chosenLabels(seasons, 0, 1, 40, wide)).toEqual([
      { index: 0.5, text: "2014-15 to 2019-20", priority: 1 },
    ]);
  });

  it("draws two labels when the chosen seasons are far enough apart", () => {
    expect(chosenLabels(seasons, 2, 0, 300, wide)).toEqual([
      { index: 2, text: "2023-24", priority: 1 },
      { index: 0, text: "2014-15", priority: 1 },
    ]);
  });

  it("writes the caption from the key the numbers were asked for, never the current choice", () => {
    const nameOf = (id: number) => (id === 1001 ? "Marlo Quill" : "A player");
    expect(eraCaption("p=1001&from=2023-24&to=1995-96", nameOf)).toBe(
      "Marlo Quill in 2023-24, moved to 1995-96",
    );
  });
});

describe("system fit kept answer", () => {
  it("keeps an old answer only for the same player and the same team", () => {
    expect(keepsFitAnswer("p=1&t=5", { player: 1, team: 5 })).toBe(true);
    expect(keepsFitAnswer("p=1&t=6", { player: 1, team: 5 })).toBe(false);
    expect(keepsFitAnswer("p=2&t=5", { player: 1, team: 5 })).toBe(false);
  });
});

describe("system fit shared scale", () => {
  it("is symmetric around no change and wide enough for every range", () => {
    const [low, high] = fitDomain([
      { factor: { point: 1.02, lo: 0.99, hi: 1.05 } },
      { factor: { point: 0.98, lo: 0.95, hi: 1.0 } },
    ]);
    expect(low + high).toBeCloseTo(2, 10);
    expect(high).toBeGreaterThan(1.05);
  });

  it("keeps a visible scale when every factor is exactly no change", () => {
    const [low, high] = fitDomain([{ factor: { point: 1, lo: 1, hi: 1 } }]);
    expect(high - low).toBeGreaterThan(0);
  });
});

describe("testing page wording", () => {
  it("writes each verdict in a word", () => {
    expect(verdictWord("beats")).toBe("Beats");
    expect(verdictWord("ties")).toBe("Ties");
    expect(verdictWord("loses")).toBe("Loses");
  });

  it("says when a range held less often than it should", () => {
    expect(coverageWords(0.62, 0.95)).toBe("Fewer than it should.");
    expect(coverageWords(0.97, 0.95)).toBe("As it should, or more.");
    expect(coverageWords(0.95, 0.95)).toBe("As it should, or more.");
  });

  it("groups the results by the first tool page they show, in the order of the file", () => {
    const groups = groupByTool([
      test({ key: "a", pages: ["team", "swap"], stat: null }),
      test({ key: "b", pages: ["eras"] }),
      test({ key: "c", pages: ["team"], stat: null }),
    ]);
    expect(groups.map((g) => g.tool)).toEqual(["team", "eras"]);
    expect(groups[0]?.tests.map((t) => t.key)).toEqual(["a", "c"]);
  });

  it("puts a result that shows on no tool in a last group, so every counted result is shown", () => {
    const tests = [
      test({ key: "a", pages: ["team"], stat: null }),
      test({ key: "shrink", pages: [], stat: null }),
    ];
    const groups = groupByTool(tests);
    expect(groups.map((g) => g.tool)).toEqual(["team", null]);
    expect(groups.flatMap((g) => g.tests)).toHaveLength(tests.length);
  });

  it("shows one decimal more when two different errors look equal at two decimals", () => {
    expect(shrinkErrorSentence({ before: 4.421, after: 4.424 }, "ties")).toBe(
      "In the test seasons the typical miss for net rating went from 4.421 to 4.424 points per 100 possessions. A gap that small can be luck. The rule was set before we saw that score.",
    );
  });

  it("takes the net rating verdict from its own row, never from the two numbers", () => {
    const error = { before: 4.42, after: 4.51 };
    expect(shrinkErrorSentence(error, "ties")).toBe(
      "In the test seasons the typical miss for net rating went from 4.42 to 4.51 points per 100 possessions. A gap that small can be luck. The rule was set before we saw that score.",
    );
    expect(shrinkErrorSentence(error, "loses")).toBe(
      "In the test seasons the typical miss for net rating went from 4.42 to 4.51 points per 100 possessions, so it hurt there. The rule was set before we saw that score.",
    );
    expect(shrinkErrorSentence({ before: 4.51, after: 4.42 }, "beats")).toBe(
      "In the test seasons the typical miss for net rating went from 4.51 to 4.42 points per 100 possessions, so it helped there.",
    );
  });

  it("gives the numbers only, with no judgement, when the file has no row for the pull", () => {
    expect(shrinkErrorSentence({ before: 4.42, after: 4.51 }, null)).toBe(
      "In the test seasons the typical miss for net rating went from 4.42 to 4.51 points per 100 possessions.",
    );
  });

  it("says the pull in words, with the share and its range from the file and the team seasons it was learned on", () => {
    expect(
      learnedPullSentence({ factor: 0.7200549877838386, lo: 0.647563524328674, hi: 0.8030430991185427, n: 750 }),
    ).toBe(
      "Each rating keeps 72% of its distance from the average, likely between 65% and 80%. This was learned from earlier projections of 750 team seasons.",
    );
  });

  it("gives the share of simulator test-game possessions with no usage adjustment", () => {
    expect(usageMissingSentence(0.5410841666666667)).toBe(
      "In the simulator's test games, 54% of possessions had a five that got no usage adjustment.",
    );
  });

  it("writes a pair of scores with at least three significant figures", () => {
    expect(scorePair(0.0034, 0.0031)).toEqual(["0.00340", "0.00310"]);
    expect(scorePair(4.1, 3.6)).toEqual(["4.10", "3.60"]);
    expect(scorePair(0.5, 0.5)).toEqual(["0.500", "0.500"]);
  });

  it("adds decimals while two different scores would read the same", () => {
    expect(scorePair(0.2264, 0.234)).toEqual(["0.226", "0.234"]);
    expect(scorePair(0.2264, 0.2247)).toEqual(["0.226", "0.225"]);
    expect(scorePair(0.0027132, 0.0027608)).toEqual(["0.00271", "0.00276"]);
    expect(scorePair(4.5083, 5.5341)).toEqual(["4.51", "5.53"]);
    expect(scorePair(0.12344, 0.12349)).toEqual(["0.1234", "0.1235"]);
  });

  it("splits the era tests into the grid and the table below it, and counts every one", () => {
    const grid = [
      test({ key: "a", stat: "fga", baseline: "Rank matching" }),
      test({ key: "b", stat: "fga", baseline: "Pace adjustment" }),
    ];
    const awkward = [
      ...grid,
      test({ key: "dup", stat: "fga", baseline: "Rank matching" }),
      test({ key: "none", stat: null }),
      test({ key: "unknown", stat: "fg2_pct" as TestResult["stat"], baseline: "Rank matching" }),
    ];
    const split = splitEraTests(awkward);
    expect(split.cells.map((t) => t.key)).toEqual(["a", "b"]);
    expect(split.rest.map((t) => t.key)).toEqual(["dup", "none", "unknown"]);
    expect(split.cells.length + split.rest.length).toBe(awkward.length);
  });

  it("keeps the 3-point percentage tests out of the grid, since their baselines belong to no other stat", () => {
    const split = splitEraTests([
      test({ key: "pct", stat: "fg3_pct", baseline: "Last season's 3-point percentage carried over" }),
      test({ key: "fga", stat: "fga", baseline: "Rank matching" }),
    ]);
    expect(split.cells.map((t) => t.key)).toEqual(["fga"]);
    expect(split.rest.map((t) => t.key)).toEqual(["pct"]);
  });

  it("captions the grid with its metric, cases and seasons, in words", () => {
    expect(
      gridCaption([
        test({ key: "a", metric: "Mean squared error", n: 300, heldout: "1995-96 to 2023-24" }),
        test({ key: "b", metric: "Mean squared error", n: 300, heldout: "1995-96 to 2023-24" }),
      ]),
    ).toBe("Mean squared error, 300 cases, 1995-96 to 2023-24.");
  });

  it("captions each metric with its own cases when the grid mixes two metrics", () => {
    expect(
      gridCaption([
        test({ key: "a", metric: "Typical miss", n: 6444, heldout: "Test players, held back from the fit" }),
        test({ key: "b", metric: "Squared error", n: 5781, heldout: "Test pairs, held back from the fit" }),
      ]),
    ).toBe(
      "Typical miss, 6,444 cases. Test players, held back from the fit. Squared error, 5,781 cases. Test pairs, held back from the fit.",
    );
  });

  it("gives the file's own wording a sentence of its own when it names no season", () => {
    expect(
      gridCaption([
        test({ metric: "Mean squared error", n: 300, heldout: "Test players, held back from the fit" }),
      ]),
    ).toBe("Mean squared error, 300 cases. Test players, held back from the fit.");
  });

  it("keeps the seasons beside the cases when another test of the metric names none", () => {
    expect(
      gridCaption([
        test({ key: "a", metric: "Squared error", n: 300, heldout: "Test players, held back from the fit" }),
        test({ key: "b", metric: "Squared error", n: 300, heldout: "1995-96 to 2023-24" }),
      ]),
    ).toBe("Squared error, 300 cases, 1995-96 to 2023-24. Test players, held back from the fit.");
  });

  it("words the simulator's pull by the verdict and gives both scores with enough decimals", () => {
    const shrink = (verdict: "beats" | "ties" | "loses") =>
      test({ key: "simulator-shrink", pages: ["simulator"], verdict, modelScore: 0.2264, baselineScore: 0.234 });
    expect(shrinkSimulatorSentence(shrink("ties"))).toBe(
      "In the simulator it made no clear difference on the test games: 0.226 with it, 0.234 without, lower is better. A gap that small can be luck. The rule was set before we saw that score.",
    );
    expect(shrinkSimulatorSentence(shrink("loses"))).toBe(
      "It made the simulator worse on the test games: 0.226 with it, 0.234 without, lower is better. The rule was set before we saw that score.",
    );
    expect(shrinkSimulatorSentence(shrink("beats"))).toBe(
      "It made the simulator better on the test games: 0.226 with it, 0.234 without, lower is better. The rule was set before we saw that score.",
    );
    expect(shrinkSimulatorSentence(null)).toBeNull();
  });
});

describe("tested page counts", () => {
  it("counts wins, ties and losses", () => {
    const tests = [
      test({ verdict: "beats" }),
      test({ key: "b", verdict: "ties" }),
      test({ key: "c", verdict: "ties" }),
      test({ key: "d", verdict: "loses" }),
    ];
    expect(tallies(tests)).toEqual({ beats: 1, ties: 2, loses: 1 });
    expect(countSentence(tallies(tests))).toBe("1 win, 2 ties, 1 loss.");
  });

  it("uses plural forms for zero and many", () => {
    expect(countSentence({ beats: 0, ties: 1, loses: 3 })).toBe("0 wins, 1 tie, 3 losses.");
  });
});

/** The fixture's meta.json, as the exporter wrote it. */
function fixtureTests(): TestResult[] {
  const meta = JSON.parse(
    readFileSync(new URL("../fixtures/data/meta.json", import.meta.url), "utf8"),
  ) as Meta;
  return meta.tests;
}

describe("testing page rows", () => {
  it("draws the System fit loss from the fixture as a row of its own", () => {
    const fit = groupByTool(fixtureTests()).find((g) => g.tool === "fit");
    expect(fit?.tests.map((t) => [t.key, t.verdict])).toEqual([["system-fit-style", "loses"]]);
  });

  it("draws every counted test: the grid cells plus the table rows, for the fixture and an awkward list", () => {
    const awkward = [
      test({ key: "a", stat: "fga", baseline: "Rank matching" }),
      test({ key: "b", stat: "fga", baseline: "Rank matching" }),
      test({ key: "c", stat: null }),
      test({ key: "d", stat: "pts", baseline: "Pace adjustment", pages: ["eras"] }),
      test({ key: "e", pages: [], stat: null }),
    ];
    for (const tests of [fixtureTests(), awkward]) {
      const drawn = groupByTool(tests).reduce((sum, group) => {
        if (group.tool !== "eras") return sum + group.tests.length;
        const { cells, rest } = splitEraTests(group.tests);
        return sum + cells.length + rest.length;
      }, 0);
      expect(drawn).toBe(tests.length);
    }
  });
});

describe("the Era machine's example, opened when the address names nothing", () => {
  const exampleSeasons = ["1994-95", "1995-96", "1996-97"];
  const jordanLike: EraPlayer = { id: EXAMPLE_PLAYER_ID, name: "Example", seasons: [1, 2] };
  const bare: Decoded<EraState> = { state: { player: null, from: null, to: null }, dropped: [] };
  const example: EraState = { player: EXAMPLE_PLAYER_ID, from: EXAMPLE_FROM_SEASON, to: "1996-97" };

  it("is the example player, moved from 1995-96 to the last season in the index", () => {
    expect(eraExample([jordanLike], exampleSeasons)).toEqual(example);
  });

  it("is not shown when the example player is not in the files", () => {
    expect(eraExample([{ ...jordanLike, id: 1 }], exampleSeasons)).toBeNull();
  });

  it("is not shown when the example season is not in the index", () => {
    expect(eraExample([jordanLike], ["1994-95", "1996-97"])).toBeNull();
  });

  it("is not shown when the example player did not play the example season", () => {
    expect(eraExample([{ ...jordanLike, seasons: [0] }], exampleSeasons)).toBeNull();
  });

  it("opens the example when the address names no part at all", () => {
    expect(opensWithExample(bare, "", example).state).toEqual(example);
  });

  it("switches the example off when the address holds any part, even a broken one", () => {
    const named: Decoded<EraState> = { state: { player: null, from: null, to: null }, dropped: [] };
    expect(opensWithExample(named, "p=999999", example)).toBe(named);
    expect(opensWithExample(named, "utm=1", example)).toBe(named);
  });

  it("opens as today when there is no example", () => {
    expect(opensWithExample(bare, "", null)).toBe(bare);
  });
});

describe("the System fit example, opened when the address names nothing", () => {
  const sortedRoster = (ids: readonly number[]): Slot[] => ids.map((playerId, i) => ({ playerId, minutes: 40 - i }));
  const fieldFor = (best: number, second: number): FieldFile => ({
    seasons: [
      { season: "2024-25", teamId: second, abbr: "B", name: "B", net: 1, ortg: 110, drtg: 109 },
      { season: "2025-26", teamId: best, abbr: "A", name: "A", net: 9, ortg: 118, drtg: 109 },
      { season: "2025-26", teamId: second, abbr: "B", name: "B", net: 2, ortg: 111, drtg: 109 },
    ],
  });
  const teamsWith = (best: TeamsFile["teams"][number], second: TeamsFile["teams"][number]): TeamsFile => ({
    season: "2025-26",
    teams: [best, second],
  } as TeamsFile);
  const bestTeam = { id: 1, abbr: "A", city: "Alpha", name: "Ones", pace: 100, roster: sortedRoster([10, 11, 12]) };
  const secondTeam = { id: 2, abbr: "B", city: "Beta", name: "Twos", pace: 100, roster: sortedRoster([20]) };

  it("is the most-minutes player of the best team who has fit data, on the second team", () => {
    const fitIds = new Set([11, 12, 20]);
    expect(fitExample(fieldFor(1, 2), teamsWith(bestTeam, secondTeam), fitIds)).toEqual({ player: 11, team: 2 });
  });

  it("skips players with no fit data", () => {
    expect(fitExample(fieldFor(1, 2), teamsWith(bestTeam, secondTeam), new Set([12]))).toEqual({ player: 12, team: 2 });
  });

  it("is not shown when nobody on the best team has fit data", () => {
    expect(fitExample(fieldFor(1, 2), teamsWith(bestTeam, secondTeam), new Set([20]))).toBeNull();
  });
});
