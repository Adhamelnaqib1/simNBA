import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import * as ui from "@/components/ui";
import { BigFigure } from "@/components/ui/BigFigure";
import { DroppedNote } from "@/components/ui/DroppedNote";
import { LoadState } from "@/components/ui/LoadState";
import { shownFor } from "@/components/ui/TeamYearPicker";
import { Button } from "@/components/ui/Button";
import { count, percent, plain, sharePercent, signed, span } from "@/components/ui/format";
import { MinutesSlider } from "@/components/ui/MinutesSlider";
import { mayBreakInside, staysWhole } from "@/components/ui/cellWords";
import { RangeMark } from "@/components/ui/RangeMark";
import { RangeTable } from "@/components/ui/RangeTable";
import { playerDetail, sharedNames } from "@/components/ui/playerDetail";
import { problemSentence } from "@/components/ui/problemText";
import { searchNames } from "@/components/ui/search";
import { TestNote } from "@/components/ui/TestNote";
import { joinWords, partialPbpLine, tierWords } from "@/components/ui/words";
import { BeforeAfter } from "@/components/charts/BeforeAfter";
import { MarginHistogram } from "@/components/charts/MarginHistogram";
import histogramStyles from "@/components/charts/MarginHistogram.module.css";
import teamFieldStyles from "@/components/charts/TeamField.module.css";
import { TeamField } from "@/components/charts/TeamField";
import { homeAwayShares } from "@/components/charts/shares";
import { linearScale, niceDomain, niceTicks } from "@/components/charts/scale";
import { insideRange, isInside, PLOT_INSET, stackDots, type StackLayout } from "@/components/charts/stack";
import type { Estimate, Problem, Side } from "@/lib/results/types";
import type { FieldPoint, Player } from "@/lib/data/types";
import { Answer, type AnswerProps } from "@/components/pages/frame/Answer";
import type { AnswerState } from "@/lib/results/useAnswer";
const MINUS = "\u2212";

/** A fixed pseudo-random sequence, so generated data is the same on every run. */
function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

/** Normal values with the given mean and standard deviation (Box-Muller, seeded). */
function gaussian(n: number, mean: number, sd: number, seed: number): number[] {
  const random = seeded(seed);
  return Array.from({ length: n }, () => {
    const u = Math.max(random(), 1e-12);
    const v = random();
    return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  });
}

describe("signed", () => {
  it("writes a plus for a positive value and a real minus for a negative one", () => {
    expect(signed(7.4)).toBe("+7.4");
    expect(signed(-0.7)).toBe(`${MINUS}0.7`);
  });

  it("writes zero without a sign, and never -0.0", () => {
    expect(signed(0)).toBe("0.0");
    expect(signed(-0)).toBe("0.0");
    expect(signed(-0.04)).toBe("0.0");
    expect(signed(0.04)).toBe("0.0");
  });

  it("rounds half away from zero at the .05 edge", () => {
    expect(signed(0.05)).toBe("+0.1");
    expect(signed(-0.05)).toBe(`${MINUS}0.1`);
    expect(signed(0.15)).toBe("+0.2");
    expect(signed(2.25)).toBe("+2.3");
    expect(signed(-2.25)).toBe(`${MINUS}2.3`);
    expect(signed(1.449)).toBe("+1.4");
  });

  it("rounds a decimal edge up even where binary floats fall just below it", () => {
    expect(signed(0.285, 2)).toBe("+0.29");
    expect(plain(1.005, 2)).toBe("1.01");
  });

  it("takes the number of digits", () => {
    expect(signed(3.14159, 2)).toBe("+3.14");
    expect(signed(-3, 0)).toBe(`${MINUS}3`);
    expect(signed(0.5, 0)).toBe("+1");
  });

  it("refuses a value that is not a number", () => {
    expect(() => signed(Number.NaN)).toThrow(RangeError);
    expect(() => signed(Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });
});

describe("plain and count", () => {
  it("writes no plus sign and keeps a real minus sign", () => {
    expect(plain(115.3)).toBe("115.3");
    expect(plain(-4.4)).toBe(`${MINUS}4.4`);
    expect(plain(-0.04)).toBe("0.0");
  });

  it("rounds at the .05 edge like signed", () => {
    expect(plain(0.25)).toBe("0.3");
    expect(plain(110.05)).toBe("110.1");
  });

  it("puts thousands separators in counts", () => {
    expect(count(2000)).toBe("2,000");
    expect(count(999)).toBe("999");
    expect(count(1234567)).toBe("1,234,567");
    expect(count(0)).toBe("0");
  });
});

describe("the one entry of the shared parts", () => {
  it("gives the pages the count and share formats", () => {
    expect(ui.count(2000)).toBe("2,000");
    expect(ui.sharePercent(0.999)).toBe("over 99%");
  });
});

describe("percent", () => {
  it("turns a fraction into a whole percentage by default", () => {
    expect(percent(0.234)).toBe("23%");
    expect(percent(0.5)).toBe("50%");
    expect(percent(0)).toBe("0%");
  });

  it("rounds at the half point and keeps the minus sign", () => {
    expect(percent(0.125)).toBe("13%");
    expect(percent(-0.05)).toBe(`${MINUS}5%`);
  });

  it("takes a number of digits", () => {
    expect(percent(0.0875, 1)).toBe("8.8%");
  });
});

describe("sharePercent", () => {
  it("writes a share as a whole percentage", () => {
    expect(sharePercent(0.234)).toBe("23%");
    expect(sharePercent(0.5)).toBe("50%");
  });

  it("writes exact 0 and 1 as 0% and 100%", () => {
    expect(sharePercent(0)).toBe("0%");
    expect(sharePercent(1)).toBe("100%");
  });

  it("never writes 0% or 100% for a share that is not exactly 0 or 1", () => {
    expect(sharePercent(0.004)).toBe("under 1%");
    expect(sharePercent(0.996)).toBe("over 99%");
  });
});

describe("span", () => {
  it("writes both ends with the format given", () => {
    expect(span(0, 13.9, signed)).toBe("0.0 to +13.9");
    expect(span(-2.1, 7.1, signed)).toBe(`${MINUS}2.1 to +7.1`);
  });

  it("keeps the order the ends are given in", () => {
    expect(span(1, 2, plain)).toBe("1.0 to 2.0");
  });
});

describe("homeAwayShares", () => {
  it("writes the home share and the away share as 100 minus the shown home share", () => {
    expect(homeAwayShares(0.5049)).toEqual({ home: "50%", away: "50%" });
    expect(homeAwayShares(0.505)).toEqual({ home: "51%", away: "49%" });
    expect(homeAwayShares(0.01)).toEqual({ home: "1%", away: "99%" });
  });

  it("never reads 0% or 100% for a share that is not exactly 0 or 1", () => {
    expect(homeAwayShares(0.004)).toEqual({ home: "under 1%", away: "over 99%" });
    expect(homeAwayShares(0.996)).toEqual({ home: "over 99%", away: "under 1%" });
  });

  it("writes exact 0 and 1 as 0% and 100%", () => {
    expect(homeAwayShares(0)).toEqual({ home: "0%", away: "100%" });
    expect(homeAwayShares(1)).toEqual({ home: "100%", away: "0%" });
  });
});

describe("searchNames", () => {
  const players = [
    { id: 1, name: "Mateo Ñúñez-Ruiz" },
    { id: 2, name: "Nikola Jokić" },
    { id: 3, name: "Ja'Len O'Neale" },
    { id: 4, name: "Dennis Nikolov" },
    { id: 5, name: "Kiri Brandt" },
  ];

  it("finds a name with the accents left out", () => {
    expect(searchNames(players, "nunez").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "jokic").map((p) => p.id)).toEqual([2]);
  });

  it("ignores case", () => {
    expect(searchNames(players, "KIRI").map((p) => p.id)).toEqual([5]);
  });

  it("treats a hyphen as a space and ignores apostrophes in every form", () => {
    expect(searchNames(players, "nunez-ruiz").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "nunez ruiz").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "oneale").map((p) => p.id)).toEqual([3]);
    expect(searchNames(players, "o'neale").map((p) => p.id)).toEqual([3]);
    expect(searchNames(players, "o\u2019neale").map((p) => p.id)).toEqual([3]);
    expect(searchNames(players, "o`neale").map((p) => p.id)).toEqual([3]);
  });

  it("drops full stops, so initials match with or without the dots", () => {
    const initials = [{ id: 7, name: "P.J. Washington" }, { id: 8, name: "T.J. McConnell" }];
    expect(searchNames(initials, "pj washington").map((p) => p.id)).toEqual([7]);
    expect(searchNames(initials, "P.J. Washington").map((p) => p.id)).toEqual([7]);
    expect(searchNames(initials, "tj mcconnell").map((p) => p.id)).toEqual([8]);
  });

  it("finds a hyphenated first name written with no space", () => {
    const hyphen = [{ id: 9, name: "Karl-Anthony Towns" }];
    expect(searchNames(hyphen, "karlanthony").map((p) => p.id)).toEqual([9]);
  });

  it("folds đ, ø and ł to their plain letters", () => {
    const folded = [
      { id: 10, name: "Đorđe Ivanović" },
      { id: 11, name: "Øystein Lund" },
      { id: 12, name: "Łukasz Nowak" },
    ];
    expect(searchNames(folded, "dorde").map((p) => p.id)).toEqual([10]);
    expect(searchNames(folded, "oystein").map((p) => p.id)).toEqual([11]);
    expect(searchNames(folded, "lukasz").map((p) => p.id)).toEqual([12]);
  });

  it("matches the start of any word and not the middle of one", () => {
    expect(searchNames(players, "ruiz").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "uiz")).toEqual([]);
  });

  it("needs no exact order of the words", () => {
    expect(searchNames(players, "jokic nik").map((p) => p.id)).toEqual([2]);
  });

  it("puts the best matches first, whatever the list's own order", () => {
    // Dennis is listed first but only contains "nik" inside a word after the first name.
    const reversed = [players[3], players[1]].filter(
      (p): p is { id: number; name: string } => p !== undefined,
    );
    expect(searchNames(reversed, "nik").map((p) => p.id)).toEqual([2, 4]);
  });

  it("returns everyone for an empty search and nobody for a name that is not there", () => {
    expect(searchNames(players, "   ")).toHaveLength(5);
    expect(searchNames(players, "zzz")).toEqual([]);
  });

  it("costs less than one pass that normalises every name, with 3,000 players", () => {
    // A clock limit fails on a busy computer, so the search is timed against a pass over the same
    // names that every search must make, measured in the same run. Measured here the search runs
    // at 0.1 to 0.5 of that pass; a search ten times slower would run at 1 to 5 times it.
    const random = seeded(42);
    const syllables = ["ka", "to", "mi", "re", "sen", "ba", "lo", "dra", "ín", "ñu"];
    const pick = (): string => syllables[Math.floor(random() * syllables.length)] ?? "ka";
    const many = Array.from({ length: 3000 }, (_, id) => ({
      id,
      name: `${pick()}${pick()} ${pick()}${pick()}-${pick()}`,
    }));
    const pass = (): unknown =>
      many.map((player) =>
        player.name.normalize("NFD").replace(/\p{Diacritic}/gu, "").toLowerCase().split(/[\s-]+/),
      );
    // The fastest of many runs is the cost of the work; other load only adds time to a run.
    const fastest = (work: () => unknown): number => {
      work();
      return Math.min(
        ...Array.from({ length: 15 }, () => {
          const started = performance.now();
          work();
          return performance.now() - started;
        }),
      );
    };
    const keys = ["k", "ka", "kat", "katom", "katom ba", "ka ba", "ñu", "ñu ka"];
    const baseline = fastest(pass);
    for (const key of keys) {
      const ratio = fastest(() => searchNames(many, key)) / baseline;
      expect(ratio, key).toBeLessThan(1);
    }
  });
});

describe("words", () => {
  it("joins a list in words", () => {
    expect(joinWords([])).toBe("");
    expect(joinWords(["box scores"])).toBe("box scores");
    expect(joinWords(["box scores", "rotation data"])).toBe("box scores and rotation data");
    expect(joinWords(["a", "b", "c"])).toBe("a, b and c");
  });

  it("names the data tiers in plain words", () => {
    expect(tierWords(["pbp", "rotation", "box"])).toBe(
      "play-by-play, rotation data and box scores",
    );
    expect(tierWords(["shot zones"])).toBe("shot zones");
  });

  it("names the system fit's tiers as the page reads them", () => {
    expect(tierWords(["box", "shot zones", "tracking", "play types"])).toBe(
      "box scores, shot zones, player tracking and play types",
    );
  });

  it("says that some 1996-97 games have no play-by-play, only when a team or season of that year is on the page", () => {
    const line = "Some 1996-97 games have no play-by-play, so the minutes come from the games that do.";
    expect(partialPbpLine(["2026-27", "1996-97"])).toBe(line);
    expect(partialPbpLine([null, "1996-97"])).toBe(line);
    expect(partialPbpLine(["2025-26", null])).toBeNull();
    expect(partialPbpLine([])).toBeNull();
  });
});

describe("player words in the shared parts", () => {
  // Text a reader sees and comments a developer reads: a player is "they", never he or she.
  const folders = ["components/ui", "components/pages/frame", "app/parts/ui", "app/parts/frame"];
  const pronoun = /\b(he|him|his|she|her|hers|himself|herself)\b/i;

  it("never uses a pronoun for a player in the source of these folders", () => {
    const webDir = fileURLToPath(new URL("../..", import.meta.url));
    const offenders: string[] = [];
    for (const folder of folders) {
      for (const name of readdirSync(join(webDir, folder), { recursive: true }) as string[]) {
        if (!/\.tsx?$/.test(name) || /\.test\./.test(name)) continue;
        const lines = readFileSync(join(webDir, folder, name), "utf8").split("\n");
        lines.forEach((line, index) => {
          if (pronoun.test(line)) offenders.push(`${folder}/${name}:${index + 1}`);
        });
      }
    }
    expect(offenders).toEqual([]);
  });
});

describe("DroppedNote", () => {
  const render = (items: Parameters<typeof DroppedNote>[0]["items"]): string =>
    renderToStaticMarkup(createElement(DroppedNote, { items }));

  it("does not print the player's name again when the text already has it", () => {
    const markup = render([
      { text: "Keanu Abara is not on Kestrels", playerName: "Keanu Abara" },
    ]);
    expect(markup).toContain("<li>Keanu Abara is not on Kestrels</li>");
    expect(markup).not.toContain("Keanu Abara: Keanu Abara");
  });

  it("prints the player's name before a text that does not have it", () => {
    expect(render([{ text: "is not on Kestrels", playerName: "Keanu Abara" }])).toContain(
      "<li>Keanu Abara: is not on Kestrels</li>",
    );
  });

  it("writes no white space between the lead line and the first item", () => {
    const markup = render([{ text: "A pick is not in the data" }]);
    expect(markup).toContain("<p>The shared link left out:</p><ul");
  });
});

describe("problemSentence", () => {
  const nameOf = (id: number): string => (id === 7 ? "Ana Lopez" : "someone");

  it("says how far the minutes are from 240 and how to fix it", () => {
    expect(problemSentence({ kind: "minutes_total", total: 236 }, nameOf)).toBe(
      "The minutes add up to 236 and must add up to 240: change them until they do.",
    );
    expect(problemSentence({ kind: "minutes_total", total: 240.5 }, nameOf)).toContain(
      "240.5",
    );
  });

  it("names the player whose minutes are over 48", () => {
    expect(
      problemSentence({ kind: "minutes_player", playerId: 7, minutes: 52 }, nameOf),
    ).toBe("No player can play more than 48 minutes, so lower Ana Lopez from 52 to 48 or less.");
  });

  it("says a team needs five players with minutes and how many it has", () => {
    expect(problemSentence({ kind: "too_few_players", count: 4 }, nameOf)).toBe(
      "A team needs five players with minutes. This one has 4, so give another player minutes or add one.",
    );
  });

  it("reads right with no player with minutes and with exactly one", () => {
    expect(problemSentence({ kind: "too_few_players", count: 0 }, nameOf)).toBe(
      "A team needs five players with minutes. This one has 0, so give another player minutes or add one.",
    );
    expect(problemSentence({ kind: "too_few_players", count: 1 }, nameOf)).toBe(
      "A team needs five players with minutes. This one has 1, so give another player minutes or add one.",
    );
  });
});

describe("problemSentence for every kind", () => {
  const nameOf = (id: number): string => (id === 7 ? "Ana Lopez" : "Ben Ortiz");
  const sideName = (side: Side): string => (side === "home" || side === "a" ? "Boston" : "Miami");

  it("says something is still missing", () => {
    expect(problemSentence({ kind: "incomplete" }, nameOf)).toBe(
      "Something is still missing: finish your choices to see the numbers.",
    );
  });

  it("says a player is listed twice and asks to take one of them off", () => {
    expect(problemSentence({ kind: "duplicate_player", playerId: 7 }, nameOf)).toBe(
      "Ana Lopez is listed twice, so take one of them off.",
    );
  });

  it("says a player is not in the data and asks for someone else", () => {
    expect(problemSentence({ kind: "unknown_player", playerId: 7 }, nameOf)).toBe(
      "Ana Lopez is not in this data, so pick someone else.",
    );
  });

  it("says there is not enough data on a player and asks for someone else", () => {
    expect(problemSentence({ kind: "no_player_data", playerId: 7 }, nameOf)).toBe(
      "There is not enough data on Ana Lopez for this, so pick someone else.",
    );
  });

  it("says a player did not play in the season and asks for another", () => {
    expect(
      problemSentence({ kind: "did_not_play", playerId: 7, season: "2024-25" }, nameOf),
    ).toBe("Ana Lopez did not play in 2024-25, so pick another season.");
  });

  it("names the team in the minutes sentence when the side and its name are given", () => {
    expect(
      problemSentence({ kind: "minutes_total", total: 236, side: "home" }, nameOf, sideName),
    ).toBe(
      "The minutes for Boston add up to 236 and must add up to 240: change them until they do.",
    );
  });

  it("keeps the minutes sentence without a team when no side name is given", () => {
    expect(problemSentence({ kind: "minutes_total", total: 236, side: "home" }, nameOf)).toBe(
      "The minutes add up to 236 and must add up to 240: change them until they do.",
    );
  });

  it("names the team in the team size sentence when the side and its name are given", () => {
    expect(
      problemSentence({ kind: "too_few_players", count: 4, side: "away" }, nameOf, sideName),
    ).toBe(
      "A team needs five players with minutes. Miami has 4, so give another player minutes or add one.",
    );
  });

  it("leaves the side out of a player's minutes sentence", () => {
    expect(
      problemSentence(
        { kind: "minutes_player", playerId: 7, minutes: 52, side: "home" },
        nameOf,
        sideName,
      ),
    ).toBe("No player can play more than 48 minutes, so lower Ana Lopez from 52 to 48 or less.");
  });

  it("writes a half minute as it is", () => {
    expect(problemSentence({ kind: "minutes_player", playerId: 7, minutes: 48.5 }, nameOf)).toBe(
      "No player can play more than 48 minutes, so lower Ana Lopez from 48.5 to 48 or less.",
    );
  });

  it("asks for the minutes of a player to be set again when they are not a number from 0 to 48", () => {
    for (const minutes of [Number.NaN, -3, Number.POSITIVE_INFINITY]) {
      expect(problemSentence({ kind: "minutes_player", playerId: 7, minutes }, nameOf)).toBe(
        "The minutes for Ana Lopez are not a number from 0 to 48, so set them again.",
      );
    }
  });

  it("asks for the minutes to be set again when their total is not a number", () => {
    for (const total of [Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(problemSentence({ kind: "minutes_total", total }, nameOf)).toBe(
        "The minutes do not add up to a number, so set them again.",
      );
      expect(problemSentence({ kind: "minutes_total", total, side: "home" }, nameOf, sideName)).toBe(
        "The minutes do not add up to a number, so set them again.",
      );
    }
  });

  describe("every sentence, with and without a side", () => {
    const problems: readonly Problem[] = [
      { kind: "incomplete" },
      { kind: "minutes_total", total: 236 },
      { kind: "minutes_total", total: 236, side: "home" },
      { kind: "minutes_total", total: 240.5, side: "away" },
      { kind: "minutes_total", total: Number.NaN, side: "home" },
      { kind: "minutes_total", total: Number.POSITIVE_INFINITY },
      { kind: "minutes_player", playerId: 7, minutes: 52 },
      { kind: "minutes_player", playerId: 7, minutes: 52, side: "home" },
      { kind: "minutes_player", playerId: 7, minutes: 48.5 },
      { kind: "minutes_player", playerId: 7, minutes: Number.NaN },
      { kind: "minutes_player", playerId: 7, minutes: -1, side: "away" },
      { kind: "minutes_player", playerId: 7, minutes: Number.POSITIVE_INFINITY },
      { kind: "too_few_players", count: 3 },
      { kind: "too_few_players", count: 4, side: "away" },
      { kind: "duplicate_player", playerId: 7 },
      { kind: "unknown_player", playerId: 7 },
      { kind: "no_player_data", playerId: 7 },
      { kind: "did_not_play", playerId: 7, season: "2024-25" },
    ];
    const pronoun = /\b(he|she|his|her|hers|him|himself|herself)\b/i;

    it("never prints NaN, Infinity or undefined", () => {
      for (const problem of problems) {
        for (const name of [undefined, sideName]) {
          const sentence = problemSentence(problem, nameOf, name);
          expect(sentence).not.toMatch(/NaN|Infinity|undefined/);
        }
      }
    });

    it("never uses a pronoun for a player", () => {
      for (const problem of problems) {
        for (const name of [undefined, sideName]) {
          expect(problemSentence(problem, nameOf, name)).not.toMatch(pronoun);
        }
      }
    });

    it("ends each sentence with one full stop", () => {
      for (const problem of problems) {
        for (const name of [undefined, sideName]) {
          const sentence = problemSentence(problem, nameOf, name);
          expect(sentence).toMatch(/[^.]\.$/);
        }
      }
    });
  });
});

describe("scales", () => {
  it("maps the ends of the domain to the ends of the range", () => {
    const x = linearScale([-10, 10], [0, 300]);
    expect(x(-10)).toBe(0);
    expect(x(10)).toBe(300);
    expect(x(0)).toBe(150);
  });

  it("puts a degenerate domain in the middle of the range", () => {
    expect(linearScale([5, 5], [0, 300])(5)).toBe(150);
  });

  it("gives evenly spaced round ticks inside the domain", () => {
    expect(niceTicks([-15, 15], 5)).toEqual([-15, -10, -5, 0, 5, 10, 15]);
    expect(niceTicks([0, 1], 4)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
  });

  it("gives one tick for a domain without spread", () => {
    expect(niceTicks([5, 5], 6)).toEqual([5]);
  });

  it("takes ends that differ only by float noise as one value", () => {
    expect(niceTicks([0.3, 0.30000000000000004], 6)).toEqual([0.3]);
    expect(niceTicks([1e15, 1e15 + 1], 6)).toEqual([1e15]);
    expect(niceDomain([0.3, 0.30000000000000004])).toEqual(niceDomain([0.3]));
  });

  it("gives round ticks for large values that do differ", () => {
    expect(niceTicks([1e9, 1e9 + 100], 5)).toEqual([0, 20, 40, 60, 80, 100].map((x) => 1e9 + x));
  });

  it("gives no ticks, and always ends, for a domain that is no domain", () => {
    for (const domain of [[5, -5], [Number.NaN, 1], [0, Number.POSITIVE_INFINITY]] as const) {
      expect(niceTicks(domain, 6)).toEqual([]);
    }
  });

  it("covers every value with a domain that ends on round numbers", () => {
    const values = [-12.3, 0.4, 8.9, 21.05];
    const [lo, hi] = niceDomain(values);
    for (const value of values) {
      expect(value).toBeGreaterThanOrEqual(lo);
      expect(value).toBeLessThanOrEqual(hi);
    }
    expect(Number.isInteger(lo / 5)).toBe(true);
    expect(Number.isInteger(hi / 5)).toBe(true);
  });
});

describe("stackDots", () => {
  /** The layout of a field that is known to fit. */
  function placed(...input: Parameters<typeof stackDots>): StackLayout {
    const layout = stackDots(...input);
    if (layout === null) throw new Error("the dots do not fit");
    return layout;
  }

  /** Checks one layout: every dot near its value, inside the plot, no two touching. */
  function checkLayout(values: readonly number[], width: number, height: number): void {
    const domain = niceDomain(values);
    const scale = linearScale(domain, [PLOT_INSET, width - PLOT_INSET]);
    const layout = placed(values, domain, { width, height, radius: 3.5, gap: 2 });
    const { radius, gap, cell, dots } = layout;
    expect(dots).toHaveLength(values.length);
    dots.forEach((dot, i) => {
      expect(dot.index).toBe(i);
      expect(Math.abs(dot.x - scale(values[i] ?? 0)), `dot ${i}`).toBeLessThanOrEqual(cell / 2 + 1e-9);
      expect(dot.x).toBeGreaterThanOrEqual(radius);
      expect(dot.x).toBeLessThanOrEqual(width - radius);
      expect(dot.y).toBeGreaterThanOrEqual(radius);
      expect(dot.y).toBeLessThanOrEqual(height - radius);
    });
    const minimum = 2 * radius + gap - 1e-9;
    // One assertion on the list: an expect per pair took seconds for 892 dots.
    const touching: string[] = [];
    for (let i = 0; i < dots.length; i += 1) {
      for (let j = i + 1; j < dots.length; j += 1) {
        const a = dots[i];
        const b = dots[j];
        if (a === undefined || b === undefined) continue;
        if (Math.hypot(a.x - b.x, a.y - b.y) < minimum) touching.push(`${i} and ${j}`);
      }
    }
    expect(touching, "dots that touch").toEqual([]);
  }

  for (const width of [208, 278, 640, 1216]) {
    for (const n of [570, 700, 892]) {
      it(`places ${n} seasons (sd 5) at ${width}px: near their value, inside, apart`, () => {
        checkLayout(gaussian(n, 0, 5, width + n), width, 240);
      });
    }
  }

  it("never moves a dot to the wrong side of a band by more than half a cell", () => {
    const values = gaussian(570, 0, 5, 3);
    const width = 278;
    const band: Estimate = { point: 0, lo: -4, hi: 4 };
    const domain = niceDomain(values);
    const scale = linearScale(domain, [PLOT_INSET, width - PLOT_INSET]);
    const layout = placed(values, domain, { width, height: 240, radius: 3.5, gap: 2 });
    const slack = layout.cell / 2 + 1e-9;
    layout.dots.forEach((dot, i) => {
      const value = values[i] ?? 0;
      if (value < band.lo) expect(dot.x).toBeLessThanOrEqual(scale(band.lo) + slack);
      if (value > band.hi) expect(dot.x).toBeGreaterThanOrEqual(scale(band.hi) - slack);
    });
  });

  it("shrinks the dots until the tallest stack fits, and never throws", () => {
    const values = gaussian(700, 0, 5, 11);
    const domain = niceDomain(values);
    const layout = placed(values, domain, { width: 208, height: 60, radius: 3.5, gap: 2 });
    expect(layout.radius).toBeLessThan(3.5);
    expect(layout.dots).toHaveLength(700);
    for (const dot of layout.dots) expect(dot.y).toBeLessThanOrEqual(60 - layout.radius);
  });

  it("gives no layout, rather than overlap dots, when even the smallest dots cannot fit", () => {
    const stacked = Array.from({ length: 1000 }, () => 0);
    expect(stackDots(stacked, [-10, 10], { width: 208, height: 10, radius: 3.5, gap: 2 })).toBeNull();
  });

  it("gives no layout for a full field in a box a few pixels wide", () => {
    const values = gaussian(570, 0, 5, 5);
    expect(
      stackDots(values, niceDomain(values), { width: 12, height: 240, radius: 3.5, gap: 2 }),
    ).toBeNull();
  });

  it("keeps each dot's index with its value and stacks from the baseline", () => {
    const layout = placed([0, 0, 0, 5], [-10, 10], { width: 300, height: 240, radius: 3.5, gap: 2 });
    expect(layout.dots.map((d) => d.index)).toEqual([0, 1, 2, 3]);
    expect(layout.dots[0]?.y).toBe(240 - layout.radius);
  });

  it("puts a dot further right for a higher value", () => {
    const layout = placed([-8, 8], [-10, 10], { width: 300, height: 240, radius: 3.5, gap: 2 });
    expect(layout.dots[1]?.x).toBeGreaterThan(layout.dots[0]?.x ?? Number.POSITIVE_INFINITY);
  });

  it("counts the values inside a likely range, ends included", () => {
    expect(insideRange([-1, 0, 2, 5, 13.9, 14], { point: 7, lo: 0, hi: 13.9 })).toBe(4);
    expect(isInside(13.9, { point: 7, lo: 0, hi: 13.9 })).toBe(true);
  });
});

/** A minimal field of team seasons, for the team field's markup. */
function seasonsOf(values: readonly number[]): FieldPoint[] {
  return values.map((net, i) => ({
    season: "2024-25",
    teamId: i,
    abbr: "KES",
    name: "Northfield Kestrels",
    net,
    ortg: 110,
    drtg: 110,
  }));
}

/** Count of attributes with this value in a rendered page. */
function attrCount(markup: string, attr: string, value: string): number {
  return markup.split(`${attr}="${value}"`).length - 1;
}

describe("TeamField markup", () => {
  const values = gaussian(570, 0, 5, 21);
  const estimate: Estimate = { point: -8.9, lo: -15.9, hi: -1.9 };
  const markup = renderToStaticMarkup(
    createElement(TeamField, { seasons: seasonsOf(values), estimate }),
  );

  it("draws one dot for every real team season", () => {
    expect(attrCount(markup, "data-inside", "yes") + attrCount(markup, "data-inside", "no")).toBe(570);
  });

  it("colours the dots inside the range green and the rest grey, and counts them right", () => {
    expect(attrCount(markup, "data-inside", "yes")).toBe(insideRange(values, estimate));
    expect(markup).toContain(`data-inside="yes" class="${teamFieldStyles.dotIn}"`);
    expect(markup).toContain(`data-inside="no" class="${teamFieldStyles.dotOut}"`);
  });

  it("draws the band with a real width", () => {
    const match = /data-role="band"[^>]*width="([0-9.]+)"/.exec(markup);
    expect(Number(match?.[1] ?? 0)).toBeGreaterThan(0);
  });

  it("states the count in its summary", () => {
    expect(markup).toContain("570 real team seasons by net rating");
  });

  it("says the likely range in one whole sentence", () => {
    expect(markup).toContain(
      ` This team is likely between ${MINUS}15.9 and ${MINUS}1.9, at ${MINUS}8.9. `,
    );
  });

  it("says how many seasons fall inside the range, ends included", () => {
    const nets = [-16, -15.9, -8, -1.9, -1.8, 4];
    const small = renderToStaticMarkup(
      createElement(TeamField, { seasons: seasonsOf(nets), estimate }),
    );
    expect(small).toContain(" 3 of 6 seasons fall inside that range.");
  });
});

describe("TeamField with no room for its dots", () => {
  const render = (estimate: Estimate): string =>
    renderToStaticMarkup(
      createElement(TeamField, { seasons: seasonsOf(Array.from({ length: 570 }, () => 5)), estimate }),
    );

  it("draws no dots, says so in one sentence and offers the table", () => {
    const markup = render({ point: 4, lo: 0, hi: 8 });
    expect(markup).not.toContain("<circle");
    expect(markup).toContain(
      "The dots do not fit here, so switch on Show as table to see every season.",
    );
    expect(markup).toContain('role="switch"');
    expect(markup).not.toContain("arrow keys");
    expect(markup).toContain("570 of 570 seasons fall inside that range.");
  });

  it("survives ratings and an estimate that are all one number", () => {
    expect(render({ point: 5, lo: 5, hi: 5 })).toContain("The dots do not fit here");
  });
});

describe("MarginHistogram markup", () => {
  const margins = [
    { margin: -2, games: 30 },
    { margin: 0, games: 10 },
    { margin: 3, games: 50 },
  ];
  const markup = renderToStaticMarkup(
    createElement(MarginHistogram, {
      margins,
      homeName: "Kestrels",
      awayName: "Lanterns",
      margin: { point: 0.5, lo: -20, hi: 21 },
      homeWins: { point: 0.5, lo: 0.45, hi: 0.55 },
    }),
  );

  it("colours home wins green, away wins the second colour and a level game neutral", () => {
    expect(markup).toContain(`data-sign="home" class="${histogramStyles.home} "`);
    expect(markup).toContain(`data-sign="away" class="${histogramStyles.away} "`);
    expect(markup).toContain(`data-sign="level" class="${histogramStyles.level} "`);
    expect(markup).toMatch(/data-sign="home"/);
    expect(markup.split('data-sign="home"').length - 1).toBe(1);
    expect(markup.split('data-sign="away"').length - 1).toBe(1);
    expect(markup.split('data-sign="level"').length - 1).toBe(1);
  });

  it("says the count, the average and the middle 95% of games once, in signed team words", () => {
    expect(markup).toContain(
      "<p>90 games. Average margin: Kestrels by 0.5. Most games land between Lanterns by 20 and Kestrels by 21.</p>",
    );
    expect(markup).not.toContain("Middle 95% of games:");
    expect(markup).not.toContain("Likely");
  });
});

describe("MarginHistogram wording", () => {
  const render = (margins: { margin: number; games: number }[], homeWins: number): string =>
    renderToStaticMarkup(
      createElement(MarginHistogram, {
        margins,
        homeName: "Kestrels",
        awayName: "Lanterns",
        margin: { point: 1, lo: -4, hi: 6 },
        homeWins: { point: homeWins, lo: homeWins - 0.02, hi: homeWins + 0.02 },
      }),
    );

  it("keeps each team's share of wins in the chart's accessible name, not the visible text", () => {
    const markup = render([{ margin: 2, games: 10 }, { margin: -2, games: 10 }], 0.262);
    expect(markup).toContain("Kestrels won 26%, Lanterns won 74%.");
    expect(markup).not.toMatch(/<p>[^<]*won \d+%/);
  });

  it("labels only the sides that have games", () => {
    const markup = render([{ margin: 2, games: 10 }, { margin: 0, games: 3 }], 0.7);
    expect(markup).toContain("Kestrels win");
    expect(markup).not.toContain("Lanterns win");
  });
});

describe("RangeMark markup", () => {
  const domain: [number, number] = [-15, 15];
  const render = (estimate: Estimate | null, extra: Record<string, unknown> = {}): string =>
    renderToStaticMarkup(
      createElement(RangeMark, { estimate, domain, format: signed, ...extra }),
    );

  it("says no rating in words for a missing estimate, and never 0.0", () => {
    const markup = render(null);
    expect(markup).toContain("no rating");
    expect(markup).not.toContain("0.0");
  });

  it("says the text the page gives for a missing value", () => {
    expect(render(null, { missingText: "not recorded" })).toContain("not recorded");
  });

  it("draws an arrow on each end that falls off the scale", () => {
    const markup = render({ point: -21, lo: -27.5, hi: -14 });
    expect(markup).toContain("\u2190");
    expect(render({ point: 1, lo: 0, hi: 2 })).not.toContain("\u2190");
  });

  it("draws no reference line that lies outside its domain", () => {
    expect(render({ point: 1, lo: 0, hi: 2 }, { reference: 0 })).toContain('data-role="reference"');
    expect(render({ point: 1, lo: 0, hi: 2 }, { reference: 40 })).not.toContain('data-role="reference"');
  });

  it("still gives screen readers the range when the ends are not shown", () => {
    const markup = render({ point: 1, lo: 0, hi: 2 }, { showEnds: false });
    expect(markup).toContain("between 0.0 and +2.0");
    expect(markup).not.toContain('data-role="ends"');
  });
});

describe("BeforeAfter markup", () => {
  const render = (props: Record<string, unknown> = {}): string =>
    renderToStaticMarkup(
      createElement(BeforeAfter, {
        before: { point: -1, lo: -3, hi: 1 },
        after: { point: 2, lo: 0, hi: 4 },
        domain: [-15, 15],
        format: signed,
        label: "Change in net",
        ...props,
      }),
    );

  it("labels each mark once, with Before and After in words", () => {
    const markup = render();
    expect(markup.split(">After<").length - 1).toBe(1);
    expect(markup.split(">Before<").length - 1).toBe(1);
  });

  it("draws the before mark neutral grey and the after mark in the accent", () => {
    const markup = render();
    expect(markup).toContain('data-tone="muted"');
    expect(markup).toContain('data-tone="accent"');
    expect(markup).not.toContain('data-tone="other"');
  });

  it("colours the after mark with the tone given, so a second team keeps its colour", () => {
    const markup = render({ tone: "other" });
    expect(markup).toContain('data-tone="other"');
    expect(markup).not.toContain('data-tone="accent"');
    expect(markup).toContain('data-tone="muted"');
  });

  it("draws no reference line unless one is given", () => {
    expect(render()).not.toContain('data-role="reference"');
    expect(render({ reference: 0 })).toContain('data-role="reference"');
  });

  it("writes the before range beside Before and the after range beside After", () => {
    const [beforePart, afterPart] = render().split(">After<");
    expect(beforePart).toContain(`${MINUS}3.0 to +1.0`);
    expect(beforePart).not.toContain("0.0 to +4.0");
    expect(afterPart).toContain("0.0 to +4.0");
    expect(afterPart).not.toContain(`${MINUS}3.0 to +1.0`);
  });

  it("shows its visible name", () => {
    expect(render()).toContain("Change in net");
  });

  it("writes whole ticks without a .0 and keeps the decimals of other ticks", () => {
    const whole = render({ domain: [-10, 10] });
    expect(whole).toContain(">+10<");
    expect(whole).toContain(`>${MINUS}10<`);
    expect(whole).not.toContain(`>${MINUS}10.0<`);
    expect(whole).not.toContain(">0.0<");
    const fractional = render({ domain: [0, 0.5], format: plain });
    expect(fractional).toContain(">0.2<");
    expect(fractional).toContain(">0<");
  });
});

describe("LoadState markup", () => {
  it("writes the text the page gives inside a status region", () => {
    const markup = renderToStaticMarkup(
      createElement(LoadState, { state: "empty", text: "Nothing matches these choices." }),
    );
    expect(markup).toContain("Nothing matches these choices.");
    expect(markup).toContain('role="status"');
  });
});

describe("BigFigure markup", () => {
  const estimate: Estimate = { point: 61, lo: 59, hi: 63 };
  it("says the range in the words the page gives", () => {
    const markup = renderToStaticMarkup(
      createElement(BigFigure, {
        label: "Win chance",
        estimate,
        format: (x: number) => percent(x / 100),
        size: "hero",
        rangeWords: (low: string, high: string) =>
          `Between ${low} and ${high} from game to game luck in the simulation`,
      }),
    );
    expect(markup).toContain("Between 59% and 63% from game to game luck in the simulation");
    expect(markup).not.toContain("Likely");
  });

  it("writes a percentage and says likely between", () => {
    const markup = renderToStaticMarkup(
      createElement(BigFigure, { label: "Win chance", estimate, format: (x: number) => percent(x / 100), size: "hero" }),
    );
    expect(markup).toContain("Likely between 59% and 63%");
    expect(markup).toContain('data-size="hero"');
  });

  it("uses the side size when asked", () => {
    const markup = renderToStaticMarkup(
      createElement(BigFigure, { label: "Net", estimate, format: signed, size: "side" }),
    );
    expect(markup).toContain('data-size="side"');
  });
});

describe("RangeTable markup", () => {
  const rows = [
    { key: "a", cells: { pos: "G", name: "Ana" }, range: { point: 1, lo: 0, hi: 2 } },
    { key: "b", cells: { pos: "F", name: "Ben" }, range: null, missingText: "not recorded" },
  ];
  const markup = renderToStaticMarkup(
    createElement(RangeTable, {
      caption: "Sample roster",
      columns: [
        { id: "pos", label: "Pos." },
        { id: "name", label: "Player", rowHeader: true },
      ],
      rows,
      range: { label: "Range", domain: [-15, 15], format: signed },
    }),
  );

  it("puts the columns in the order given, with the row header marked", () => {
    expect(markup.indexOf("Pos.")).toBeLessThan(markup.indexOf("Player"));
    expect(attrCount(markup, "scope", "row")).toBe(rows.length);
  });

  it("says a row's own text for a missing value", () => {
    expect(markup).toContain("not recorded");
  });

  it("gives a plain cell no class attribute when no class applies", () => {
    const plainMarkup = renderToStaticMarkup(
      createElement(RangeTable, {
        caption: "Plain cells",
        columns: [
          { id: "name", label: "Player", rowHeader: true },
          { id: "team", label: "Team" },
        ],
        rows: [{ key: "a", cells: { name: "Ana", team: "Cold River Foxes" } }],
      }),
    );
    expect(plainMarkup).toContain("<td>Cold River Foxes</td>");
    expect(plainMarkup).not.toContain('class=" "');
  });
});

describe("how the words of a table cell wrap", () => {
  it("keeps figures and single words whole, and lets several words wrap", () => {
    expect(staysWhole("24.0", true)).toBe(true);
    expect(staysWhole("12 of 48", true)).toBe(true);
    expect(staysWhole("C-F", false)).toBe(true);
    expect(staysWhole("not recorded", true)).toBe(false);
    expect(staysWhole("Cold River Foxes", false)).toBe(false);
  });

  it("goes by the column for a cell that is not plain text", () => {
    expect(staysWhole(createElement("b", null, "24.0"), true)).toBe(true);
    expect(staysWhole(createElement("b", null, "C-F"), false)).toBe(false);
  });

  it("lets only a name with a part over 12 letters break inside", () => {
    expect(mayBreakInside("Thaddeus Montgomery-Okonkwo-Lindqvist III")).toBe(false);
    expect(mayBreakInside("Ravi Chandrasekar-Holt")).toBe(false);
    expect(mayBreakInside("Giannis Antetokounmpo")).toBe(true);
    expect(mayBreakInside(createElement("a", null, "Ana"))).toBe(true);
  });
});

describe("RangeTable row rules", () => {
  const range = { label: "Range", domain: [-15, 15] as [number, number], format: signed };
  it("refuses a table without exactly one row header", () => {
    const none = () =>
      renderToStaticMarkup(
        createElement(RangeTable, {
          caption: "No header",
          columns: [{ id: "pos", label: "Pos." }],
          rows: [{ key: "a", cells: { pos: "G" } }],
        }),
      );
    const two = () =>
      renderToStaticMarkup(
        createElement(RangeTable, {
          caption: "Two headers",
          columns: [
            { id: "a", label: "A", rowHeader: true },
            { id: "b", label: "B", rowHeader: true },
          ],
          rows: [{ key: "a", cells: { a: "x", b: "y" } }],
        }),
      );
    expect(none).toThrow(RangeError);
    expect(two).toThrow(RangeError);
  });

  it("places a row on its own scale when the row brings one", () => {
    const markup = renderToStaticMarkup(
      createElement(RangeTable, {
        caption: "Row scale",
        columns: [{ id: "name", label: "Player", rowHeader: true }],
        rows: [
          {
            key: "a",
            cells: { name: "Ana" },
            range: { point: 5, lo: 4, hi: 6 },
            scale: { domain: [0, 10], format: plain },
          },
        ],
        range,
      }),
    );
    expect(markup).toContain("left:50%");
  });
});

describe("Button markup", () => {
  it("is disabled when it is disabled", () => {
    const markup = renderToStaticMarkup(createElement(Button, { isDisabled: true }, "Go"));
    expect(markup).toMatch(/disabled=""/);
  });

  it("is not disabled when it is not", () => {
    const markup = renderToStaticMarkup(createElement(Button, {}, "Go"));
    expect(markup).not.toMatch(/disabled=""/);
  });
});

describe("TestNote markup", () => {
  it("names the data tiers the answer used", () => {
    const markup = renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp", "rotation", "box"] }));
    expect(markup).toContain("play-by-play, rotation data and box scores");
    expect(markup).toContain("How it was tested");
  });
});

describe("playerDetail", () => {
  const base: Player = {
    id: 1,
    name: "Ana Lopez",
    pos: "G",
    lastSeason: "2025-26",
    teams: [1],
    draw: 0,
    o: 1,
    d: 1,
    poss: 100,
    usg: 0.2,
    shot: 0.1,
  };
  it("gives the position and says no rating when there is none", () => {
    expect(playerDetail(base)).toBe("G");
    expect(playerDetail({ ...base, draw: null })).toBe("G, no rating");
    expect(playerDetail({ ...base, pos: null, draw: null })).toBe("no position, no rating");
  });

  it("says no position listed when the name is shared, so two of one name read differently", () => {
    const tony = { ...base, name: "Tony Mitchell", draw: null };
    expect(playerDetail({ ...tony, pos: "F" }, true)).toBe("F, no rating");
    expect(playerDetail({ ...tony, pos: null }, true)).toBe("no position listed, no rating");
    expect(playerDetail({ ...tony, pos: null }, false)).toBe("no position, no rating");
  });

  it("finds the names that more than one player has", () => {
    const tony = { ...base, name: "Tony Mitchell" };
    const shared = sharedNames([tony, { ...tony, id: 2, pos: null }, base]);
    expect([...shared]).toEqual(["Tony Mitchell"]);
  });
});

describe("MinutesSlider markup", () => {
  const render = (props: Record<string, unknown> = {}): string =>
    renderToStaticMarkup(
      createElement(MinutesSlider, {
        playerName: "Ana Lopez",
        minutes: 24,
        onChange: () => undefined,
        ...props,
      }),
    );

  it("is disabled when it is given isDisabled", () => {
    expect(render({ isDisabled: true })).toMatch(/disabled/);
  });

  it("is not disabled by default", () => {
    expect(render()).not.toMatch(/disabled/);
  });

  it("takes a value above 48 and says it, so the value shown is the value given", () => {
    const markup = render({ minutes: 52 });
    expect(markup).toMatch(/max="52"/);
    expect(markup).toContain("52.0");
  });
});

describe("LoadState plain and live", () => {
  it("marks the plain look so a panel can drop its own box", () => {
    const markup = renderToStaticMarkup(
      createElement(LoadState, { state: "loading", text: "On the way.", plain: true }),
    );
    expect(markup).toContain('data-plain="true"');
  });

  it("keeps the box look and the status region by default", () => {
    const markup = renderToStaticMarkup(
      createElement(LoadState, { state: "loading", text: "On the way." }),
    );
    expect(markup).not.toContain("data-plain");
    expect(markup).toContain('role="status"');
  });

  it("is not a live region when the page says its text is announced elsewhere", () => {
    const markup = renderToStaticMarkup(
      createElement(LoadState, { state: "loading", text: "On the way.", live: false }),
    );
    expect(markup).not.toContain('role="status"');
    expect(markup).not.toContain("aria-live");
    expect(markup).toContain("On the way.");
  });
});

describe("Answer status line", () => {
  // The answer's text sits in one status line: a problem sentence is written once, never twice.
  const nameOf = (id: number) => `Player ${id}`;
  const problem = {
    kind: "too_few_players" as const,
    count: 3,
    side: undefined,
  };
  const draw = (state: AnswerState<number>) => {
    const props: AnswerProps<number> = {
      state,
      nameOf,
      idle: createElement("p", null, "Choose a team."),
      minHeight: 100,
      canKeep: () => true,
      children: (value: number) => createElement("p", null, `Value ${value}`),
    };
    return renderToStaticMarkup(createElement(Answer<number>, props));
  };

  it("writes a problem sentence once, in the only live region", () => {
    const markup = draw({ status: "problem", problem });
    const sentence =
      "A team needs five players with minutes. This one has 3, so give another player minutes or add one.";
    expect(markup.split(sentence)).toHaveLength(2);
    expect(markup.split('role="status"')).toHaveLength(2);
  });

  it("writes a failure once, in the only live region, with no nested box", () => {
    const markup = draw({ status: "failed", cause: new Error("x"), retry: () => undefined });
    expect(markup.split("The numbers could not be worked out.")).toHaveLength(2);
    expect(markup.split('role="status"')).toHaveLength(2);
    expect(markup).toContain("Retry");
  });

  it("wraps a ready answer in the same element as a kept one", () => {
    const ready = draw({ status: "ready", value: 7 });
    const kept = draw({
      status: "working",
      previous: { key: "k", value: 7 },
    });
    expect(ready).toContain("Value 7");
    expect(kept).toContain("Value 7");
    expect(ready).toContain('data-answer-body="true"');
    expect(kept).toContain('data-answer-body="true"');
    expect(kept).toContain('aria-busy="true"');
    expect(ready).not.toContain('aria-busy="true"');
  });
});

describe("the team year picker's list", () => {
  it("shows loading for a season whose answer has not come, and never another season's teams", () => {
    const teams = [{ id: 1, city: "Miami", name: "Heat", abbr: "MIA" }];
    expect(shownFor({ season: "2012-13", shown: { status: "ready", teams } }, "2012-13")).toEqual({
      status: "ready",
      teams,
    });
    expect(shownFor({ season: "2012-13", shown: { status: "ready", teams } }, "2025-26")).toEqual({
      status: "loading",
    });
    expect(shownFor({ season: "2012-13", shown: { status: "error" } }, "2025-26")).toEqual({ status: "loading" });
  });
});
