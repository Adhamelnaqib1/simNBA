import { describe, expect, it } from "vitest";

import { lineupSentence } from "@/components/pages/eras/testedLogic";
import type { SimFile } from "@/lib/data/types";

const check = (
  overrides: Partial<SimFile["lineupCheck"]>,
): SimFile["lineupCheck"] => ({
  verdict: "sampled_ok",
  difference: 0.0000935,
  z: 1.24,
  n: 2454,
  note: "",
  ...overrides,
});

const DRAWN =
  "This site draws each five from the minutes, because a team you build has no real lineups.";
// An unchanged team uses its real lineups, so the worse verdict says so in its first sentence.
const DRAWN_WORSE =
  "A team you build has no real lineups, so its fives are drawn from the minutes; an unchanged team uses its real ones.";

describe("the testing page's lineup sentence", () => {
  it("says the sampled fives did as well as real lineups, within chance, with the file's numbers", () => {
    expect(lineupSentence(check({}))).toBe(
      `${DRAWN} On 2,454 test games that did as well as real lineups: its error was 0.0001 higher, which is within chance.`,
    );
  });

  it("says lower when the sampled fives' error is below the real lineups'", () => {
    expect(lineupSentence(check({ difference: -0.0004 }))).toContain(
      "its error was 0.0004 lower, which is within chance.",
    );
  });

  it("says worse, and more than chance, when the verdict is sampled_worse", () => {
    expect(
      lineupSentence(check({ verdict: "sampled_worse", difference: 0.0123 })),
    ).toBe(
      `${DRAWN_WORSE} On 2,454 test games that did worse than real lineups: its error was 0.0123 higher, which is more than chance.`,
    );
  });

  it("says the same to four digits when the difference rounds to 0.0000", () => {
    expect(lineupSentence(check({ difference: 0.00002 }))).toContain(
      "its error was the same to four digits, which is within chance.",
    );
  });

  it("reads the game count from the file", () => {
    expect(lineupSentence(check({ n: 1230 }))).toContain("On 1,230 test games");
  });
});
