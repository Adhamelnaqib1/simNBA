import { describe, expect, it } from "vitest";

import {
  STAT_ROWS,
  defaultsFor,
  eraBands,
  marksFor,
  nextTarget,
  placeLabels,
  playerSpan,
  rangeScale,
  seasonHelp,
  statName,
  swapAllowed,
} from "@/components/pages/eras/eraLogic";
import { fitVerdict } from "@/components/pages/eras/fitLogic";
import { countSentence, tallies } from "@/components/pages/eras/testedLogic";
import type { EraIndex, EraPlayer, TestResult } from "@/lib/data/types";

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

  it("describes the player's span with the first and last season he played", () => {
    expect(playerSpan(PLAYER, INDEX)).toBe("1995-96 to 2023-24");
    expect(playerSpan(SHORT, INDEX)).toBe("1995-96 to 2010-11");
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

describe("system fit verdict", () => {
  it("says the style terms are worse, with the numbers from the file", () => {
    expect(fitVerdict({ difference: 0.107, z: 2.7 })).toBe(
      "Worse by 0.107, 2.7 standard errors.",
    );
  });

  it("says no clear difference below 1.96 standard errors", () => {
    expect(fitVerdict({ difference: 0.02, z: 1.2 })).toBe(
      "No clear difference: 0.020, 1.2 standard errors.",
    );
  });

  it("says better when the sign says it did not lose", () => {
    expect(fitVerdict({ difference: -0.05, z: -2.2 })).toBe(
      "Better by 0.050, 2.2 standard errors.",
    );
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
