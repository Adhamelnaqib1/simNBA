import { describe, expect, it } from "vitest";

import tiltGolden from "../golden/tilt.json";
import { createRng } from "@/lib/model/rng";
import { tilt } from "@/lib/model/simulate";

describe("seeded generator (xoshiro128**)", () => {
  it("gives the same stream for the same seed and stream", () => {
    const a = createRng(42, 0);
    const b = createRng(42, 0);
    for (let i = 0; i < 1000; i += 1) expect(a.next()).toBe(b.next());
  });

  it("gives a different stream for another seed", () => {
    const a = createRng(42, 0);
    const b = createRng(43, 0);
    let same = 0;
    for (let i = 0; i < 1000; i += 1) if (a.next() === b.next()) same += 1;
    expect(same).toBeLessThan(5);
  });

  it("keeps the streams of one seed apart", () => {
    const a = createRng(42, 0);
    const b = createRng(42, 1);
    let same = 0;
    for (let i = 0; i < 1000; i += 1) if (a.next() === b.next()) same += 1;
    expect(same).toBeLessThan(5);
  });

  it("returns uniforms on [0, 1) with mean 1/2 and variance 1/12 over 1e6 draws", () => {
    const rng = createRng(42, 7);
    let sum = 0;
    let sumSq = 0;
    for (let i = 0; i < 1_000_000; i += 1) {
      const u = rng.next();
      expect(u >= 0 && u < 1).toBe(true);
      sum += u;
      sumSq += u * u;
    }
    const mean = sum / 1_000_000;
    const variance = sumSq / 1_000_000 - mean * mean;
    expect(Math.abs(mean - 0.5)).toBeLessThan(0.002);
    expect(Math.abs(variance - 1 / 12)).toBeLessThan(0.001);
  });

  it("has near-zero correlation between two streams", () => {
    const a = createRng(42, 0);
    const b = createRng(42, 1);
    const n = 100_000;
    let sa = 0;
    let sb = 0;
    let sab = 0;
    for (let i = 0; i < n; i += 1) {
      const x = a.next() - 0.5;
      const y = b.next() - 0.5;
      sa += x * x;
      sb += y * y;
      sab += x * y;
    }
    expect(Math.abs(sab / Math.sqrt(sa * sb))).toBeLessThan(0.02);
  });

  it("rejects a seed that is not a 32-bit non-negative integer", () => {
    expect(() => createRng(-1, 0)).toThrow(RangeError);
    expect(() => createRng(1.5, 0)).toThrow(RangeError);
    expect(() => createRng(2 ** 32, 0)).toThrow(RangeError);
  });
});

describe("exponential tilt", () => {
  it("matches the golden tilted distributions to 1e-9", () => {
    tiltGolden.mu.forEach((mu, row) => {
      const p = tilt(tiltGolden.pi, mu);
      tiltGolden.p[row]?.forEach((expected, k) => {
        expect(Math.abs((p[k] ?? NaN) - expected)).toBeLessThan(1e-9);
      });
    });
  });

  it("gives probabilities that sum to 1 and a mean equal to mu", () => {
    for (const mu of tiltGolden.mu) {
      const p = tilt(tiltGolden.pi, mu);
      const total = p.reduce((a, b) => a + b, 0);
      const mean = p.reduce((a, b, k) => a + k * b, 0);
      expect(Math.abs(total - 1)).toBeLessThan(1e-9);
      expect(Math.abs(mean - mu)).toBeLessThan(1e-9);
    }
  });

  it("returns pi itself when mu is the mean of pi", () => {
    const pi = tiltGolden.pi;
    const mean = pi.reduce((a, b, k) => a + k * b, 0);
    const p = tilt(pi, mean);
    pi.forEach((value, k) => expect(Math.abs((p[k] ?? NaN) - value)).toBeLessThan(1e-9));
  });

  it("rejects a mu outside the open support", () => {
    expect(() => tilt(tiltGolden.pi, 0)).toThrow(RangeError);
    expect(() => tilt(tiltGolden.pi, 4)).toThrow(RangeError);
  });

  it("rejects a pi that does not sum to 1", () => {
    expect(() => tilt([0.5, 0.5, 0.5, 0, 0], 1)).toThrow(RangeError);
  });
});
