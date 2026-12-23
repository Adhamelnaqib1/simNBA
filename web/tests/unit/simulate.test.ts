import { describe, expect, it } from "vitest";

import tiltGolden from "../golden/tilt.json";
import { createRng } from "@/lib/model/rng";
import { fivesSource, sampleLineups, tilt } from "@/lib/model/simulate";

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
    let outside = 0;
    for (let i = 0; i < 1_000_000; i += 1) {
      const u = rng.next();
      if (!(u >= 0 && u < 1)) outside += 1;
      sum += u;
      sumSq += u * u;
    }
    expect(outside).toBe(0);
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

const MINUTES_240 = [48, 40, 36, 34, 30, 22, 14, 8, 8, 0];

function slotsOf(minutes: readonly number[]): { playerId: number; minutes: number }[] {
  return minutes.map((m, i) => ({ playerId: 100 + i, minutes: m }));
}

describe("sampled fives", () => {
  it("puts each player in a five with his minutes over 48, within 4 standard errors", () => {
    const n = 200_000;
    const rows = sampleLineups(slotsOf(MINUTES_240), 48, n, createRng(42, 3));
    const count = new Map<number, number>();
    for (const row of rows) {
      for (const pid of row.players) count.set(pid, (count.get(pid) ?? 0) + row.weight);
    }
    MINUTES_240.forEach((minutes, i) => {
      const share = minutes / 48;
      const seen = count.get(100 + i) ?? 0;
      const se = Math.sqrt((share * (1 - share)) / n);
      expect(Math.abs(seen / n - share)).toBeLessThanOrEqual(4 * se + 1e-12);
    });
  });

  it("never puts a player in a five twice, and every five has five players", () => {
    const rows = sampleLineups(slotsOf(MINUTES_240), 48, 20_000, createRng(42, 4));
    for (const row of rows) {
      expect(row.players).toHaveLength(5);
      expect(new Set(row.players).size).toBe(5);
    }
  });

  it("has a 48-minute player in every five and a 0-minute player in none", () => {
    const minutes = [48, 40, 36, 34, 30, 22, 14, 8, 8, 0, 0];
    const rows = sampleLineups(slotsOf(minutes), 48, 20_000, createRng(42, 5));
    for (const row of rows) {
      expect(row.players).toContain(100);
      expect(row.players).not.toContain(109);
      expect(row.players).not.toContain(110);
    }
  });

  it("counts every draw once: the weights add up to n", () => {
    const rows = sampleLineups(slotsOf(MINUTES_240), 48, 5_000, createRng(42, 6));
    expect(rows.reduce((acc, row) => acc + row.weight, 0)).toBe(5_000);
  });

  it("is the same for the same seed", () => {
    const a = sampleLineups(slotsOf(MINUTES_240), 48, 2_000, createRng(42, 7));
    const b = sampleLineups(slotsOf(MINUTES_240), 48, 2_000, createRng(42, 7));
    expect(a).toEqual(b);
  });

  it("rejects shares that do not add up to 5 players", () => {
    expect(() => sampleLineups(slotsOf([40, 40, 40, 40, 40]), 48, 10, createRng(42, 8))).toThrow(
      RangeError,
    );
  });

  it("rejects fewer than five players with minutes", () => {
    expect(() => sampleLineups(slotsOf([48, 48, 48, 48, 0]), 48, 10, createRng(42, 9))).toThrow(
      RangeError,
    );
  });
});

describe("which fives a side uses", () => {
  const check = (verdict: "sampled_ok" | "sampled_worse") => ({
    verdict,
    difference: 0,
    z: 0,
    n: 0,
    note: "",
  });
  const units = { o: { fives: [], weights: [] }, d: { fives: [], weights: [] }, players: [] };
  const real = { slots: [], pace: 100, units };
  const changed = { slots: [], pace: 100, units: null };

  it("samples an unchanged team when the check says sampled_ok", () => {
    expect(fivesSource(real, check("sampled_ok"))).toBe("sampled");
  });

  it("uses the real units of an unchanged team when the check says sampled_worse", () => {
    expect(fivesSource(real, check("sampled_worse"))).toBe("real");
  });

  it("always samples a changed team", () => {
    expect(fivesSource(changed, check("sampled_ok"))).toBe("sampled");
    expect(fivesSource(changed, check("sampled_worse"))).toBe("sampled");
  });
});
