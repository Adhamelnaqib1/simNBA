import { describe, expect, it } from "vitest";

import normalGolden from "../golden/normal.json";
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
