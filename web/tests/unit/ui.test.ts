import { describe, expect, it } from "vitest";

import { percent, plain, signed, span } from "@/components/ui/format";
import { problemSentence } from "@/components/ui/problemText";
import { searchNames } from "@/components/ui/search";
import { joinWords, tierWords } from "@/components/ui/words";
import { linearScale, niceDomain, niceTicks } from "@/components/charts/scale";
import { insideRange, stackDots } from "@/components/charts/stack";

const MINUS = "\u2212";

/** A fixed pseudo-random sequence, so generated data is the same on every run. */
function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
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

describe("plain", () => {
  it("writes no plus sign and keeps a real minus sign", () => {
    expect(plain(115.3)).toBe("115.3");
    expect(plain(-4.4)).toBe(`${MINUS}4.4`);
    expect(plain(-0.04)).toBe("0.0");
  });

  it("rounds at the .05 edge like signed", () => {
    expect(plain(0.25)).toBe("0.3");
    expect(plain(110.05)).toBe("110.1");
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

describe("span", () => {
  it("writes both ends with the format given", () => {
    expect(span(0, 13.9, signed)).toBe("0.0 to +13.9");
    expect(span(-2.1, 7.1, signed)).toBe(`${MINUS}2.1 to +7.1`);
  });

  it("keeps the order the ends are given in", () => {
    expect(span(1, 2, plain)).toBe("1.0 to 2.0");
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

  it("treats a hyphen as a space and ignores apostrophes", () => {
    expect(searchNames(players, "nunez-ruiz").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "nunez ruiz").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "oneale").map((p) => p.id)).toEqual([3]);
    expect(searchNames(players, "o'neale").map((p) => p.id)).toEqual([3]);
  });

  it("matches the start of any word and not the middle of one", () => {
    expect(searchNames(players, "ruiz").map((p) => p.id)).toEqual([1]);
    expect(searchNames(players, "uiz")).toEqual([]);
  });

  it("needs no exact order of the words", () => {
    expect(searchNames(players, "jokic nik").map((p) => p.id)).toEqual([2]);
  });

  it("puts the best matches first", () => {
    const ranked = searchNames(players, "nik").map((p) => p.id);
    expect(ranked).toEqual([2, 4]);
  });

  it("returns everyone for an empty search and nobody for a name that is not there", () => {
    expect(searchNames(players, "   ")).toHaveLength(5);
    expect(searchNames(players, "zzz")).toEqual([]);
  });

  it("stays under 50 ms a key press with 3,000 players", () => {
    const random = seeded(42);
    const syllables = ["ka", "to", "mi", "re", "sen", "ba", "lo", "dra", "ín", "ñu"];
    const pick = (): string => syllables[Math.floor(random() * syllables.length)] ?? "ka";
    const many = Array.from({ length: 3000 }, (_, id) => ({
      id,
      name: `${pick()}${pick()} ${pick()}${pick()}-${pick()}`,
    }));
    const keys = ["k", "ka", "kat", "katom", "katom ba", "ka ba", "ñu", "ñu ka"];
    for (const key of keys) {
      const started = performance.now();
      searchNames(many, key);
      expect(performance.now() - started, key).toBeLessThan(50);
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
});

describe("problemSentence", () => {
  const nameOf = (id: number): string => (id === 7 ? "Ana Lopez" : "someone");

  it("says the numbers are not connected", () => {
    expect(problemSentence({ kind: "not_connected" }, nameOf)).toBe(
      "The numbers are not connected yet.",
    );
  });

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

  it("says a team needs five players and how many it has", () => {
    expect(problemSentence({ kind: "too_few_players", count: 3 }, nameOf)).toBe(
      "A team needs five players, and this one has 3, so add players until it has five.",
    );
  });

  it("says the season has no record and asks for another", () => {
    expect(problemSentence({ kind: "not_recorded", season: "1995-96" }, nameOf)).toBe(
      "The 1995-96 season has no record for this, so pick another season.",
    );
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

/** 570 values in the shape of team seasons: most near zero, a few far out. */
function fieldValues(count: number): number[] {
  const random = seeded(7);
  return Array.from({ length: count }, () => (random() + random() + random() - 1.5) * 20);
}

describe("stackDots", () => {
  const radius = 3.4;
  const gap = 2;
  const diameter = 2 * radius;
  const height = 240;

  function overlaps(dots: readonly { x: number; y: number }[]): boolean {
    const minimum = diameter + gap - 1e-9;
    for (let i = 0; i < dots.length; i += 1) {
      for (let j = i + 1; j < dots.length; j += 1) {
        const a = dots[i];
        const b = dots[j];
        if (a === undefined || b === undefined) continue;
        if (Math.hypot(a.x - b.x, a.y - b.y) < minimum) return true;
      }
    }
    return false;
  }

  for (const width of [300, 420, 540, 700]) {
    it(`keeps 570 dots apart and inside the plot at ${width}px`, () => {
      const values = fieldValues(570);
      const domain = niceDomain(values);
      const dots = stackDots(values, domain, { width, height, radius, gap });
      expect(dots).toHaveLength(570);
      expect(overlaps(dots)).toBe(false);
      for (const dot of dots) {
        expect(dot.x).toBeGreaterThanOrEqual(radius);
        expect(dot.x).toBeLessThanOrEqual(width - radius);
        expect(dot.y).toBeGreaterThanOrEqual(radius);
        expect(dot.y).toBeLessThanOrEqual(height - radius);
      }
    });
  }

  it("keeps each dot's index with its value and stacks from the baseline", () => {
    const values = [0, 0, 0, 5];
    const dots = stackDots(values, [-10, 10], { width: 300, height, radius, gap });
    expect(dots.map((d) => d.index)).toEqual([0, 1, 2, 3]);
    expect(dots[0]?.y).toBe(height - radius);
    expect(overlaps(dots)).toBe(false);
  });

  it("puts a dot further right for a higher value", () => {
    const dots = stackDots([-8, 8], [-10, 10], { width: 300, height, radius, gap });
    expect(dots[1]?.x).toBeGreaterThan(dots[0]?.x ?? Number.POSITIVE_INFINITY);
  });

  it("counts the values inside a likely range, ends included", () => {
    expect(insideRange([-1, 0, 2, 5, 13.9, 14], { point: 7, lo: 0, hi: 13.9 })).toBe(4);
  });
});
