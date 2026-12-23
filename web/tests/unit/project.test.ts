import { describe, expect, it } from "vitest";

import normalGolden from "../golden/normal.json";
import { mixtureEnds } from "@/lib/model/mixture";
import { normalCdf, normalPpf } from "@/lib/model/normal";

/** Relative error against a reference value (absolute error when the reference is 0). */
function relErr(actual: number, expected: number): number {
  const scale = Math.abs(expected) === 0 ? 1 : Math.abs(expected);
  return Math.abs(actual - expected) / scale;
}

describe("normal cdf and ppf against scipy", () => {
  it("cdf matches scipy to 1e-9 relative on z = -8 to 8, tails included", () => {
    normalGolden.z.forEach((z, i) => {
      expect(relErr(normalCdf(z), normalGolden.cdf[i] ?? NaN), `z=${z}`).toBeLessThanOrEqual(1e-9);
    });
  });

  it("ppf matches scipy to 1e-9 relative at p from 1e-12 to 1 - 1e-12", () => {
    normalGolden.p.forEach((p, i) => {
      expect(relErr(normalPpf(p), normalGolden.ppf[i] ?? NaN), `p=${p}`).toBeLessThanOrEqual(
        1e-9,
      );
    });
  });

  it("ppf inverts cdf on the lower half of the grid", () => {
    normalGolden.z
      .filter((z) => z <= 0)
      .forEach((z) => {
        expect(relErr(normalPpf(normalCdf(z)), z), `z=${z}`).toBeLessThanOrEqual(1e-9);
      });
  });

  it("is exactly symmetric about 0 for the cdf", () => {
    expect(normalCdf(0)).toBe(0.5);
    expect(normalCdf(1.3) + normalCdf(-1.3)).toBeCloseTo(1, 15);
  });

  it("rejects probabilities outside (0, 1)", () => {
    expect(() => normalPpf(0)).toThrow(RangeError);
    expect(() => normalPpf(1)).toThrow(RangeError);
    expect(() => normalPpf(Number.NaN)).toThrow(RangeError);
  });
});

describe("mixtureEnds", () => {
  it("is the normal interval for a single draw", () => {
    const { lo, hi } = mixtureEnds(Float64Array.of(4), 2);
    expect(lo).toBeCloseTo(4 + 2 * normalPpf(0.025), 9);
    expect(hi).toBeCloseTo(4 + 2 * normalPpf(0.975), 9);
  });

  it("puts exactly 2.5% and 97.5% of the equal mixture below its ends", () => {
    const means = Float64Array.from([-3, 0.5, 1, 7.25, 7.5, 12]);
    const sd = 1.75;
    const mass = (x: number): number => {
      let total = 0;
      for (const m of means) total += normalCdf((x - m) / sd);
      return total / means.length;
    };
    const { lo, hi } = mixtureEnds(means, sd);
    expect(mass(lo)).toBeCloseTo(0.025, 10);
    expect(mass(hi)).toBeCloseTo(0.975, 10);
  });

  it("shifts with the means and does not depend on their order", () => {
    const means = Float64Array.from([10, 13, 9.5, 11]);
    const shifted = Float64Array.from([110, 113, 109.5, 111]);
    const base = mixtureEnds(means, 2);
    const moved = mixtureEnds(shifted, 2);
    const reordered = mixtureEnds(Float64Array.from([11, 9.5, 13, 10]), 2);
    expect(moved.lo).toBeCloseTo(base.lo + 100, 9);
    expect(moved.hi).toBeCloseTo(base.hi + 100, 9);
    expect(reordered).toEqual(base);
  });

  it("does not change its input", () => {
    const means = Float64Array.from([1, 2, 3]);
    mixtureEnds(means, 1);
    expect(Array.from(means)).toEqual([1, 2, 3]);
  });

  it("refuses an empty list, a non-positive sd and a non-finite mean", () => {
    expect(() => mixtureEnds(new Float64Array(0), 1)).toThrow(RangeError);
    expect(() => mixtureEnds(Float64Array.of(1), 0)).toThrow(RangeError);
    expect(() => mixtureEnds(Float64Array.of(Number.NaN), 1)).toThrow(RangeError);
  });
});
