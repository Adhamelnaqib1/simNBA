import { describe, expect, it } from "vitest";

import { measureDomains } from "@/components/pages/games/measureScale";

describe("measureDomains", () => {
  it("fits the net scale to every value, keeps a line at 0 and leaves room at both ends", () => {
    const { net } = measureDomains({ net: [2.5, 9.0, 4.1], rating: [] });
    expect(net[0]).toBeLessThan(0);
    expect(net[1]).toBeGreaterThan(9.0);
  });

  it("keeps the net scale to the values when they are all negative, still with 0 inside", () => {
    const { net } = measureDomains({ net: [-6, -2], rating: [] });
    expect(net[0]).toBeLessThan(-6);
    expect(net[1]).toBeGreaterThanOrEqual(0);
  });

  it("gives offence and defence one shared scale that fits both", () => {
    const { rating } = measureDomains({ net: [], rating: [104, 112, 99.5, 118] });
    expect(rating[0]).toBeLessThan(99.5);
    expect(rating[1]).toBeGreaterThan(118);
    expect(rating[0]).toBeGreaterThan(90);
  });

  it("does not add room that is wider than the values need", () => {
    const { rating } = measureDomains({ net: [], rating: [100, 110] });
    expect(rating[1] - rating[0]).toBeLessThan(25);
  });

  it("gives a flat set of values a usable, non-empty scale", () => {
    const { net, rating } = measureDomains({ net: [0, 0], rating: [110, 110] });
    expect(net[1]).toBeGreaterThan(net[0]);
    expect(rating[1]).toBeGreaterThan(rating[0]);
  });

  it("is a pure function of its values", () => {
    const input = { net: [1, -3], rating: [105, 111] };
    expect(measureDomains(input)).toEqual(measureDomains({ net: [1, -3], rating: [105, 111] }));
  });
});
