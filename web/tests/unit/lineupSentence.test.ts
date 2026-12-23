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
      `${DRAWN} On 2,454 test games that did worse than real lineups: its error was 0.0123 higher, which is more than chance.`,
    );
  });

  it("reads the game count from the file", () => {
    expect(lineupSentence(check({ n: 1230 }))).toContain("On 1,230 test games");
  });
});
