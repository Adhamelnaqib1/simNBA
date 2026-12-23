import { describe, expect, test } from "vitest";

import type { Slot } from "@/lib/data/types";
import {
  addSlot,
  removeSlot,
  replaceSlots,
  setMinutes,
  totalMinutes,
} from "@/lib/state/minutes";

function slots(...pairs: [number, number][]): Slot[] {
  return pairs.map(([playerId, minutes]) => ({ playerId, minutes }));
}

function ids(list: readonly Slot[]): number[] {
  return list.map((s) => s.playerId);
}

function minutesOf(list: readonly Slot[]): number[] {
  return list.map((s) => s.minutes);
}

/** A small seeded generator (mulberry32) so the random rosters are the same on every run. */
function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe("setMinutes", () => {
  test("the others share the difference in proportion, so the team stays at 240", () => {
    const start = slots([1, 40], [2, 40], [3, 40], [4, 40], [5, 40], [6, 40]);
    const change = setMinutes(start, 1, 30);
    expect(minutesOf(change.slots)).toEqual([30, 42, 42, 42, 42, 42]);
    expect(totalMinutes(change.slots)).toBe(240);
    expect(change.moved).toEqual([2, 3, 4, 5, 6]);
  });

  test("a share that would pass 48 goes on to the others, in proportion, until placed", () => {
    const start = slots([1, 24], [2, 36], [3, 36], [4, 48], [5, 48], [6, 48]);
    const change = setMinutes(start, 1, 12);
    expect(minutesOf(change.slots)).toEqual([12, 42, 42, 48, 48, 48]);
    expect(change.moved).toEqual([2, 3]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("a player at 0.0 stays at 0.0 while others can take minutes", () => {
    const start = slots([1, 48], [2, 48], [3, 40], [4, 40], [5, 32], [6, 0], [7, 32]);
    const change = setMinutes(start, 1, 40);
    expect(minutesOf(change.slots)).toEqual([40, 48, 42.2, 42.2, 33.8, 0, 33.8]);
    expect(change.moved).not.toContain(6);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("a player at 0.0 takes minutes when nobody else can", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48], [6, 0]);
    const change = setMinutes(start, 5, 40);
    expect(minutesOf(change.slots)).toEqual([48, 48, 48, 48, 40, 8]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("a team that did not add to 240 is brought to 240 by the call", () => {
    const start = slots([1, 30], [2, 30], [3, 30], [4, 30], [5, 30]);
    const change = setMinutes(start, 1, 48);
    expect(minutesOf(change.slots)).toEqual([48, 48, 48, 48, 48]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("the slot order never changes and the input is not mutated", () => {
    const start = slots([3, 40], [1, 40], [2, 40], [4, 40], [5, 40], [6, 40]);
    const before = JSON.stringify(start);
    const change = setMinutes(start, 2, 20);
    expect(ids(change.slots)).toEqual([3, 1, 2, 4, 5, 6]);
    expect(JSON.stringify(start)).toBe(before);
  });

  test("a minute value above 48 is held at 48", () => {
    const start = slots([1, 40], [2, 40], [3, 40], [4, 40], [5, 40], [6, 40]);
    expect(minutesOf(setMinutes(start, 1, 60).slots)[0]).toBe(48);
  });

  test("a player not on the team throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => setMinutes(start, 99, 10)).toThrow(RangeError);
  });

  test("a non-finite number throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => setMinutes(start, 1, Number.NaN)).toThrow(RangeError);
    expect(() => setMinutes(start, 1, Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });

  test("a duplicate id in the team throws a RangeError", () => {
    const start = slots([1, 48], [1, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => setMinutes(start, 3, 10)).toThrow(RangeError);
  });

  test("with fewer than five players everyone stops at 48 and the total stays short", () => {
    const start = slots([1, 48], [2, 48], [3, 48]);
    const change = setMinutes(start, 1, 20);
    expect(minutesOf(change.slots)).toEqual([20, 48, 48]);
    expect(totalMinutes(change.slots)).toBe(116);
  });
});

describe("addSlot", () => {
  test("the new player is appended and the others make room in proportion", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    const change = addSlot(start, 6, 24);
    expect(ids(change.slots)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(minutesOf(change.slots)).toEqual([43.2, 43.2, 43.2, 43.2, 43.2, 24]);
    expect(change.moved).toEqual([1, 2, 3, 4, 5]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("a player already on the team throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => addSlot(start, 3, 10)).toThrow(RangeError);
  });

  test("a non-finite number throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => addSlot(start, 6, Number.NaN)).toThrow(RangeError);
  });
});

describe("removeSlot", () => {
  test("the others take his minutes in proportion, so the team stays at 240", () => {
    const start = slots([1, 40], [2, 40], [3, 40], [4, 40], [5, 40], [6, 40]);
    const change = removeSlot(start, 6);
    expect(ids(change.slots)).toEqual([1, 2, 3, 4, 5]);
    expect(minutesOf(change.slots)).toEqual([48, 48, 48, 48, 48]);
    expect(change.moved).toEqual([1, 2, 3, 4, 5]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("a player not on the team throws a RangeError", () => {
    const start = slots([1, 40], [2, 40], [3, 40], [4, 40], [5, 40], [6, 40]);
    expect(() => removeSlot(start, 99)).toThrow(RangeError);
  });
});

describe("replaceSlots", () => {
  test("a new player takes the place and minutes of the one he replaces", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    const change = replaceSlots(start, [2], [9]);
    expect(ids(change.slots)).toEqual([1, 9, 3, 4, 5]);
    expect(minutesOf(change.slots)).toEqual([48, 48, 48, 48, 48]);
    expect(change.moved).toEqual([]);
  });

  test("the first new player gets the most minutes given up, and takes that player's place", () => {
    const start = slots([1, 12], [2, 48], [3, 36], [4, 48], [5, 48], [6, 48]);
    const change = replaceSlots(start, [1, 3], [8, 9]);
    expect(ids(change.slots)).toEqual([9, 2, 8, 4, 5, 6]);
    expect(minutesOf(change.slots)).toEqual([12, 48, 36, 48, 48, 48]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("when more go out than come in, the rest is shared by the others in proportion", () => {
    const start = slots([1, 24], [2, 36], [3, 24], [4, 24], [5, 48], [6, 48], [7, 36]);
    const change = replaceSlots(start, [1, 2], [8]);
    expect(ids(change.slots)).toEqual([8, 3, 4, 5, 6, 7]);
    expect(minutesOf(change.slots)).toEqual([36, 30.9, 30.8, 48, 48, 46.3]);
    expect(change.moved).toEqual([3, 4, 7]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("when more come in than go out, the extra players get 0.0", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    const change = replaceSlots(start, [5], [8, 9]);
    expect(ids(change.slots)).toEqual([1, 2, 3, 4, 8, 9]);
    expect(minutesOf(change.slots)).toEqual([48, 48, 48, 48, 48, 0]);
    expect(totalMinutes(change.slots)).toBe(240);
  });

  test("an unknown outgoing id throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => replaceSlots(start, [99], [8])).toThrow(RangeError);
  });

  test("an incoming id already on the team throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => replaceSlots(start, [1], [2])).toThrow(RangeError);
  });

  test("an incoming id listed twice throws a RangeError", () => {
    const start = slots([1, 48], [2, 48], [3, 48], [4, 48], [5, 48]);
    expect(() => replaceSlots(start, [1], [8, 8])).toThrow(RangeError);
  });
});

describe("totalMinutes", () => {
  test("adds whole tenths so the sum does not drift", () => {
    expect(totalMinutes(slots([1, 0.1], [2, 0.2]))).toBe(0.3);
    expect(totalMinutes(slots([1, 35.5], [2, 204.5]))).toBe(240);
    expect(totalMinutes([])).toBe(0);
  });
});

describe("random rosters", () => {
  test("500 seeded rosters keep the team at 240.0, within 0 to 48, in whole tenths, in order", () => {
    const random = seeded(42);
    let checked = 0;
    while (checked < 500) {
      const count = 6 + Math.floor(random() * 8);
      const roster = randomRoster(count, random);
      if (roster === null) continue;
      const op = Math.floor(random() * 4);
      const target = roster[Math.floor(random() * roster.length)]?.playerId ?? 0;
      const change = runOp(op, roster, target, random);
      checked += 1;
      const out = change.slots;
      expect(out.every((s) => s.minutes >= 0 && s.minutes <= 48)).toBe(true);
      expect(out.every((s) => Math.abs(s.minutes * 10 - Math.round(s.minutes * 10)) < 1e-9)).toBe(
        true,
      );
      expect(totalMinutes(out)).toBe(240);
      expect(new Set(ids(out)).size).toBe(out.length);
    }
    expect(checked).toBe(500);
  });
});

/**
 * A roster of `count` players whose minutes add to exactly 240.0, or null when the draw puts one
 * player outside 0 to 48. Weights are scaled to whole tenths; the last player takes the rest.
 */
function randomRoster(count: number, random: () => number): Slot[] | null {
  const weights = Array.from({ length: count }, () => random() + 0.01);
  const sum = weights.reduce((acc, w) => acc + w, 0);
  const tenths = weights.slice(0, -1).map((w) => Math.floor((w * 2400) / sum));
  const last = 2400 - tenths.reduce((acc, t) => acc + t, 0);
  if (last < 0 || last > 480) return null;
  tenths.push(last);
  if (tenths.some((t) => t > 480)) return null;
  return tenths.map((t, i) => ({ playerId: i + 1, minutes: t / 10 }));
}

/** One random change to a roster of six or more: each kind is feasible, so the total must reach 240. */
function runOp(op: number, roster: Slot[], target: number, random: () => number) {
  const draw = Math.floor(random() * 481) / 10;
  if (op === 0) return setMinutes(roster, target, draw);
  if (op === 1) return addSlot(roster, 1000, draw);
  if (op === 2) return removeSlot(roster, target);
  return replaceSlots(roster, [target], [2000]);
}
