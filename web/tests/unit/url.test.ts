import { describe, expect, it } from "vitest";

import type { Slot } from "@/lib/data/types";
import {
  decodeEra,
  decodeFit,
  decodeSim,
  decodeSwap,
  decodeTeam,
  decodeTrade,
  encodeEra,
  encodeFit,
  encodeSim,
  encodeSwap,
  encodeTeam,
  encodeTrade,
  type KnownIds,
  type SimState,
} from "@/lib/state/url";

const KNOWN: KnownIds = {
  players: new Set(Array.from({ length: 43 }, (_, i) => 101 + i)),
  teams: new Set([1, 2, 3, 4]),
  seasons: new Set(["1995-96", "2010-11", "2023-24"]),
};

const slot = (playerId: number, minutes: number): Slot => ({ playerId, minutes });

describe("every tool round-trips its state", () => {
  it("round-trips an empty team state", () => {
    const state = { team: null, slots: [], floor: [] };
    expect(decodeTeam(encodeTeam(state), KNOWN)).toEqual({ state, dropped: [] });
    expect(decodeTeam("", KNOWN)).toEqual({ state, dropped: [] });
  });

  it("round-trips a team with edited minutes and five on the floor", () => {
    const state = {
      team: 2,
      slots: [slot(101, 34.5), slot(110, 0), slot(142, 48)],
      floor: [101, 110, 142, 103, 104],
    };
    expect(decodeTeam(encodeTeam(state), KNOWN)).toEqual({ state, dropped: [] });
  });

  it("round-trips the swap page", () => {
    const state = { team: 3, slots: [slot(105, 12.3)], out: 105, in: 120 };
    expect(decodeSwap(encodeSwap(state), KNOWN)).toEqual({ state, dropped: [] });
    const empty = { team: null, slots: [], out: null, in: null };
    expect(decodeSwap(encodeSwap(empty), KNOWN)).toEqual({ state: empty, dropped: [] });
  });

  it("round-trips the system fit and era machine pages", () => {
    const fit = { player: 110, team: 4 };
    expect(decodeFit(encodeFit(fit), KNOWN)).toEqual({ state: fit, dropped: [] });
    const era = { player: 130, from: "1995-96", to: "2023-24" };
    expect(decodeEra(encodeEra(era), KNOWN)).toEqual({ state: era, dropped: [] });
    const blank = { player: null, from: null, to: null };
    expect(decodeEra(encodeEra(blank), KNOWN)).toEqual({ state: blank, dropped: [] });
  });

  it("round-trips the simulator, both sides and the seed", () => {
    const state: SimState = {
      home: { team: 1, slots: [slot(101, 30), slot(102, 18)] },
      away: { team: 2, slots: [] },
      seed: 7,
    };
    expect(decodeSim(encodeSim(state), KNOWN)).toEqual({ state, dropped: [] });
    const blank: SimState = {
      home: { team: null, slots: [] },
      away: { team: null, slots: [] },
      seed: 42,
    };
    expect(decodeSim(encodeSim(blank), KNOWN)).toEqual({ state: blank, dropped: [] });
  });

  it("round-trips the trade lab, including edited minutes", () => {
    const state = {
      a: 1,
      b: 3,
      aOut: [101, 102],
      bOut: [120],
      minutes: [slot(120, 20), slot(103, 26.5)],
    };
    expect(decodeTrade(encodeTrade(state), KNOWN)).toEqual({ state, dropped: [] });
    const blank = { a: null, b: null, aOut: [], bOut: [], minutes: [] };
    expect(decodeTrade(encodeTrade(blank), KNOWN)).toEqual({ state: blank, dropped: [] });
  });
});

describe("bad parts are dropped and reported", () => {
  it("drops an unknown player id and keeps the valid slots", () => {
    const { state, dropped } = decodeTeam("t=2&s=999:10,101:12.5", KNOWN);
    expect(state.slots).toEqual([slot(101, 12.5)]);
    expect(dropped).toHaveLength(1);
  });

  it("drops an unknown season and keeps the other side", () => {
    const { state, dropped } = decodeEra("p=101&from=1800-01&to=2010-11", KNOWN);
    expect(state.from).toBeNull();
    expect(state.to).toBe("2010-11");
    expect(dropped).toHaveLength(1);
  });

  it("drops a player who appears twice in one team", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:10,101:20", KNOWN);
    expect(state.slots).toEqual([slot(101, 10)]);
    expect(dropped).toHaveLength(1);
  });

  it("drops a player listed on both sides of a trade", () => {
    const { state, dropped } = decodeTrade("a=1&b=2&ao=101&bo=101", KNOWN);
    expect(state.aOut).toEqual([101]);
    expect(state.bOut).toEqual([]);
    expect(dropped).toHaveLength(1);
  });

  it("drops a player on both teams of the simulator", () => {
    const { state, dropped } = decodeSim("h=1&hs=101:30&a=2&as=101:30", KNOWN);
    expect(state.home.slots).toEqual([slot(101, 30)]);
    expect(state.away.slots).toEqual([]);
    expect(dropped).toHaveLength(1);
  });

  it("drops minutes of 60 and -1, each with a sentence", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:60,102:-1", KNOWN);
    expect(state.slots).toEqual([]);
    expect(dropped).toHaveLength(2);
    for (const message of dropped) {
      expect(message.endsWith(".")).toBe(true);
      expect(message).not.toContain("\n");
    }
  });

  it("drops a truncated slot without throwing", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:12.", KNOWN);
    expect(state.slots).toEqual([]);
    expect(dropped).toHaveLength(1);
  });

  it("keeps the rest of a string with a broken percent escape", () => {
    const { state, dropped } = decodeTeam("t=%E0%A4%A&s=101:10", KNOWN);
    expect(state.team).toBeNull();
    expect(state.slots).toEqual([slot(101, 10)]);
    expect(dropped).toHaveLength(1);
  });

  it("drops a sixth player from the floor", () => {
    const { state, dropped } = decodeTeam("t=1&f=101,102,103,104,105,106", KNOWN);
    expect(state.floor).toEqual([101, 102, 103, 104, 105]);
    expect(dropped).toHaveLength(1);
  });

  it("drops an unknown team on the simulator and keeps the seed", () => {
    const { state, dropped } = decodeSim("h=77&seed=9", KNOWN);
    expect(state.home.team).toBeNull();
    expect(state.seed).toBe(9);
    expect(dropped).toHaveLength(1);
  });
});

/** The rules every decoded state obeys, whatever the input was. */
function assertValidTeamSlots(slots: Slot[], minutesMax = 48): void {
  const seen = new Set<number>();
  for (const s of slots) {
    expect(KNOWN.players.has(s.playerId)).toBe(true);
    expect(seen.has(s.playerId)).toBe(false);
    seen.add(s.playerId);
    expect(Number.isFinite(s.minutes)).toBe(true);
    expect(s.minutes).toBeGreaterThanOrEqual(0);
    expect(s.minutes).toBeLessThanOrEqual(minutesMax);
  }
}

/** A tiny seeded generator, so the 10,000 strings are the same on every run. */
function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ALPHABET = "t=&s:,.-%0123456789abcdefAB ?+fhaop_xseedo";

function randomQuery(rand: () => number): string {
  const length = Math.floor(rand() * 60);
  let text = "";
  for (let i = 0; i < length; i += 1) {
    text += ALPHABET.charAt(Math.floor(rand() * ALPHABET.length));
  }
  return text;
}

describe("decoders never throw and always give a valid state", () => {
  it("holds for 10,000 random strings in every tool", () => {
    const rand = mulberry32(42);
    for (let i = 0; i < 10_000; i += 1) {
      const query = randomQuery(rand);
      const team = decodeTeam(query, KNOWN);
      expect(team.state.team === null || KNOWN.teams.has(team.state.team)).toBe(true);
      assertValidTeamSlots(team.state.slots);
      expect(team.state.floor.length).toBeLessThanOrEqual(5);

      const swap = decodeSwap(query, KNOWN);
      assertValidTeamSlots(swap.state.slots);

      const fit = decodeFit(query, KNOWN);
      expect(fit.state.player === null || KNOWN.players.has(fit.state.player)).toBe(true);

      const era = decodeEra(query, KNOWN);
      for (const season of [era.state.from, era.state.to]) {
        expect(season === null || KNOWN.seasons.has(season)).toBe(true);
      }

      const sim = decodeSim(query, KNOWN);
      assertValidTeamSlots([...sim.state.home.slots]);
      assertValidTeamSlots([...sim.state.away.slots]);
      expect(Number.isInteger(sim.state.seed)).toBe(true);
      expect(sim.state.seed).toBeGreaterThanOrEqual(0);

      const trade = decodeTrade(query, KNOWN);
      const outs = [...trade.state.aOut, ...trade.state.bOut];
      expect(new Set(outs).size).toBe(outs.length);
      assertValidTeamSlots(trade.state.minutes);
      for (const dropped of [team, swap, fit, era, sim, trade].flatMap((d) => d.dropped)) {
        expect(dropped.length).toBeGreaterThan(0);
      }
    }
  });
});
