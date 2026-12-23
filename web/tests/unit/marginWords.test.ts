import { describe, expect, it } from "vitest";

import { marginSummary, teamBy, tickWord } from "@/components/charts/marginWords";

const est = (point: number, lo: number, hi: number) => ({ point, lo, hi });

describe("teamBy", () => {
  it("names the side that is ahead by whole points", () => {
    expect(teamBy(19.4, "Halvard", "Northfield")).toBe("Halvard by 19");
    expect(teamBy(-18.6, "Halvard", "Northfield")).toBe("Northfield by 19");
  });
  it("says level for a margin that rounds to zero", () => {
    expect(teamBy(0, "Halvard", "Northfield")).toBe("level");
    expect(teamBy(0.3, "Halvard", "Northfield")).toBe("level");
  });
});

describe("tickWord", () => {
  it("gives the points without a sign, the team names come from the axis ends", () => {
    expect(tickWord(-20)).toBe("20");
    expect(tickWord(20)).toBe("20");
    expect(tickWord(0)).toBe("0");
  });
});

describe("marginSummary", () => {
  it("says the games, the average and the middle range once each", () => {
    const text = marginSummary({
      games: 2000,
      homeName: "Halvard",
      awayName: "Northfield",
      margin: est(4.7, -19, 28),
    });
    expect(text).toBe(
      "2,000 games. Average margin: Halvard by 4.7. Most games land between Northfield by 19 and Halvard by 28.",
    );
  });
  it("reads both ends on the same side the same way", () => {
    const text = marginSummary({
      games: 500,
      homeName: "Halvard",
      awayName: "Northfield",
      margin: est(10, 2, 28),
    });
    expect(text).toContain("between Halvard by 2 and Halvard by 28.");
    const away = marginSummary({
      games: 500,
      homeName: "Halvard",
      awayName: "Northfield",
      margin: est(-10, -28, -2),
    });
    expect(away).toContain("between Northfield by 28 and Northfield by 2.");
  });
  it("says a level average as level", () => {
    const text = marginSummary({
      games: 10,
      homeName: "Halvard",
      awayName: "Northfield",
      margin: est(0, -5, 5),
    });
    expect(text).toContain("Average margin: level.");
  });
  it("does not repeat win shares", () => {
    const text = marginSummary({
      games: 2000,
      homeName: "Halvard",
      awayName: "Northfield",
      margin: est(4.7, -19, 28),
    });
    expect(text).not.toMatch(/won|%/);
  });
});
