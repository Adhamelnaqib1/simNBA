import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { Slot, TeamsFile } from "@/lib/data/types";
import {
  decodeEra,
  decodeFit,
  decodeSim,
  decodeSwap,
  decodeSeason,
  decodeTeam,
  decodeTrade,
  encodeEra,
  encodeFit,
  encodeSeason,
  encodeSim,
  encodeSwap,
  encodeTeam,
  encodeTrade,
  LINK_SEASON,
  type KnownIds,
  type SeasonState,
  type SimState,
} from "@/lib/state/url";

const KNOWN: KnownIds = {
  players: new Set(Array.from({ length: 43 }, (_, i) => 101 + i)),
  eraPlayers: new Set(Array.from({ length: 40 }, (_, i) => 1001 + i)),
  teams: new Set([1, 2, 3, 4]),
  seasons: new Set(["1995-96", "2010-11", "2023-24"]),
};

const slot = (playerId: number, minutes: number): Slot => ({ playerId, minutes });

describe("every tool round-trips its state", () => {
  it("round-trips an empty team state", () => {
    const state = { team: null, season: null, slots: [], floor: [] };
    expect(decodeTeam(encodeTeam(state), KNOWN)).toEqual({ state, dropped: [] });
    expect(decodeTeam("", KNOWN)).toEqual({ state, dropped: [] });
  });

  it("round-trips a team with edited minutes and five on the floor", () => {
    const state = {
      team: 2,
      season: "2023-24",
      slots: [slot(101, 34.5), slot(110, 0), slot(142, 48), slot(103, 20), slot(104, 12)],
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
    const era = { player: 1005, from: "1995-96", to: "2023-24" };
    expect(decodeEra(encodeEra(era), KNOWN)).toEqual({ state: era, dropped: [] });
    const blank = { player: null, from: null, to: null };
    expect(decodeEra(encodeEra(blank), KNOWN)).toEqual({ state: blank, dropped: [] });
  });

  it("round-trips the simulator, both sides and the seed", () => {
    const state: SimState = {
      home: { team: 1, season: "2010-11", slots: [slot(101, 30), slot(102, 18)] },
      away: { team: 2, season: "2023-24", slots: [] },
      seed: 7,
    };
    expect(decodeSim(encodeSim(state), KNOWN)).toEqual({ state, dropped: [] });
    const blank: SimState = {
      home: { team: null, season: null, slots: [] },
      away: { team: null, season: null, slots: [] },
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

// The real data's ids have these lengths (teams.json, players.json): team ids have 10 digits,
// newer player ids 7. A reader that takes fewer digits drops every team from a shared link.
const REAL_TEAM_ID = 1610612737;
const REAL_TEAM_ID_2 = 1610612738;
const REAL_PLAYER_ID = 1629638;
const REAL_KNOWN: KnownIds = {
  players: new Set([REAL_PLAYER_ID, REAL_PLAYER_ID + 1, REAL_PLAYER_ID + 2]),
  eraPlayers: new Set([REAL_PLAYER_ID, 1001]),
  teams: new Set([REAL_TEAM_ID, REAL_TEAM_ID_2]),
  seasons: new Set(["2023-24", "1995-96"]),
};

describe("real ids round-trip on every page", () => {
  const p1 = REAL_PLAYER_ID;
  const p2 = REAL_PLAYER_ID + 1;
  const p3 = REAL_PLAYER_ID + 2;

  it("keeps the team and its minutes", () => {
    const state = {
      team: REAL_TEAM_ID,
      season: "2023-24",
      slots: [slot(p1, 34.5), slot(p2, 12)],
      floor: [p1, p2],
    };
    expect(decodeTeam(encodeTeam(state), REAL_KNOWN)).toEqual({ state, dropped: [] });
  });

  it("keeps the swap page's team, players and incoming player", () => {
    const state = { team: REAL_TEAM_ID, slots: [slot(p1, 20)], out: p1, in: p3 };
    expect(decodeSwap(encodeSwap(state), REAL_KNOWN)).toEqual({ state, dropped: [] });
  });

  it("keeps the system fit's player and team", () => {
    const state = { player: p1, team: REAL_TEAM_ID_2 };
    expect(decodeFit(encodeFit(state), REAL_KNOWN)).toEqual({ state, dropped: [] });
  });

  it("keeps the era machine's player and both seasons", () => {
    const state = { player: REAL_PLAYER_ID, from: "1995-96", to: "2023-24" };
    expect(decodeEra(encodeEra(state), REAL_KNOWN)).toEqual({ state, dropped: [] });
  });

  it("keeps the simulator's two teams and their players", () => {
    const state: SimState = {
      home: { team: REAL_TEAM_ID, season: "2023-24", slots: [slot(p1, 30)] },
      away: { team: REAL_TEAM_ID_2, season: "2023-24", slots: [slot(p2, 25)] },
      seed: 42,
    };
    expect(decodeSim(encodeSim(state), REAL_KNOWN)).toEqual({ state, dropped: [] });
  });

  it("keeps the trade lab's two teams and minutes", () => {
    const state = {
      a: REAL_TEAM_ID,
      b: REAL_TEAM_ID_2,
      aOut: [p1],
      bOut: [p2],
      minutes: [slot(p3, 18)],
    };
    expect(decodeTrade(encodeTrade(state), REAL_KNOWN)).toEqual({ state, dropped: [] });
  });

  it("drops a team id with one digit too many", () => {
    const { state, dropped } = decodeFit(`p=${REAL_PLAYER_ID}&t=${REAL_TEAM_ID}0`, REAL_KNOWN);
    expect(state.team).toBeNull();
    // The text tells this apart from an id of the right length that the data does not have.
    expect(dropped.map((d) => d.text)).toEqual([
      "The team in the link is not a number, so it was left out.",
    ]);
  });
});

describe("minutes are whole tenths and keep the team total", () => {
  it("writes each minute as tenths of a minute", () => {
    const text = encodeTeam({ team: 1, slots: [slot(101, 34.5), slot(102, 12.3)], floor: [], season: null });
    expect(text).toBe("t=1&s=101:345,102:123");
  });

  it("spreads the rounding by largest remainder so the tenths add to the rounded total", () => {
    const slots = [slot(101, 10.25), slot(102, 10.25), slot(103, 19.5)];
    const text = encodeTeam({ team: 1, slots, floor: [], season: null });
    expect(text).toBe("t=1&s=101:103,102:102,103:195");
    const total = decodeTeam(text, KNOWN).state.slots.reduce((sum, s) => sum + s.minutes, 0);
    expect(total).toBeCloseTo(40, 9);
  });

  it("keeps 240 minutes for 2,000 random teams of eleven, and moves no player more than 0.1", () => {
    const rand = mulberry32(7);
    const players = [...KNOWN.players];
    for (let team = 0; team < 2000; team += 1) {
      const chosen = shuffled(players, rand).slice(0, 11);
      const weights = chosen.map(() => 0.8 + 0.4 * rand());
      const sum = weights.reduce((a, b) => a + b, 0);
      const original = chosen.map((playerId, i) => slot(playerId, (240 * (weights[i] ?? 1)) / sum));
      const decoded = decodeTeam(encodeTeam({ team: 1, slots: original, floor: [], season: null }), KNOWN);
      expectRoundTripKeeps240(decoded.state.slots, original);
    }
  });

  it("keeps the 240 minutes of the uneven fixture team", () => {
    const team = fixtureTeams().teams.find((t) => t.id === 4);
    if (team === undefined) throw new Error("fixture team 4 is missing");
    const decoded = decodeTeam(encodeTeam({ team: 4, slots: team.roster, floor: [], season: null }), KNOWN);
    expectRoundTripKeeps240(decoded.state.slots, team.roster);
  });
});

describe("bad parts are dropped and reported", () => {
  it("never uses a pronoun in a sentence about a dropped part", () => {
    const pronoun = /\b(he|she|his|her|hers|him|himself|herself)\b/i;
    const broken = [
      `p=${REAL_PLAYER_ID}&t=${REAL_TEAM_ID}0`,
      `p=999999&t=999999&o=999999&i=${REAL_PLAYER_ID}`,
      `t=${REAL_TEAM_ID}&s=${REAL_PLAYER_ID}:60,${REAL_PLAYER_ID}:-1`,
      `t=${REAL_TEAM_ID}&s=${REAL_PLAYER_ID}:100&f=${REAL_PLAYER_ID},${REAL_PLAYER_ID}`,
      `h=${REAL_TEAM_ID}&a=${REAL_TEAM_ID}&hs=${REAL_PLAYER_ID}:50&as=999999:10`,
    ];
    for (const text of broken) {
      const sentences = [
        ...decodeTeam(text, REAL_KNOWN).dropped,
        ...decodeSwap(text, REAL_KNOWN).dropped,
        ...decodeSim(text, REAL_KNOWN).dropped,
      ].map((d) => d.text);
      expect(sentences.length).toBeGreaterThan(0);
      for (const sentence of sentences) expect(sentence).not.toMatch(pronoun);
    }
  });

  it("drops an unknown player id and keeps the valid slots", () => {
    const { state, dropped } = decodeTeam("t=2&s=999:100,101:125", KNOWN);
    expect(state.slots).toEqual([slot(101, 12.5)]);
    expect(dropped).toHaveLength(1);
  });

  it("drops an unknown season and keeps the other side", () => {
    const { state, dropped } = decodeEra("p=1001&from=1800-01&to=2010-11", KNOWN);
    expect(state.from).toBeNull();
    expect(state.to).toBe("2010-11");
    expect(dropped).toHaveLength(1);
  });

  it("drops a player who appears twice in one team", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:100,101:200", KNOWN);
    expect(state.slots).toEqual([slot(101, 10)]);
    expect(dropped).toHaveLength(1);
  });

  it("drops a player listed on both sides of a trade", () => {
    const { state, dropped } = decodeTrade("a=1&b=2&ao=101&bo=101", KNOWN);
    expect(state.aOut).toEqual([101]);
    expect(state.bOut).toEqual([]);
    expect(dropped).toHaveLength(1);
  });

  it("keeps a player on both sides of the simulator: the page settles which side the player leaves", () => {
    const { state, dropped } = decodeSim("h=1&hs=101:300&a=2&as=101:250", KNOWN);
    expect(state.home.slots).toEqual([slot(101, 30)]);
    expect(state.away.slots).toEqual([slot(101, 25)]);
    expect(dropped).toEqual([]);
  });

  it("drops a player listed twice on one side of the simulator, on either side", () => {
    const text = "A player is already placed, so this place was left out.";
    const home = decodeSim("h=1&hs=101:300,101:200&a=2&as=102:300", KNOWN);
    expect(home.state.home.slots).toEqual([slot(101, 30)]);
    expect(home.dropped).toEqual([{ text, playerId: 101 }]);
    const away = decodeSim("h=1&hs=102:300&a=2&as=101:300,101:200", KNOWN);
    expect(away.state.away.slots).toEqual([slot(101, 30)]);
    expect(away.dropped).toEqual([{ text, playerId: 101 }]);
  });

  it("drops minutes of 60 and -1, each with a sentence", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:600,102:-10", KNOWN);
    expect(state.slots).toEqual([]);
    expect(dropped).toHaveLength(1);
    for (const part of dropped) {
      expect(part.text.endsWith(".")).toBe(true);
      expect(part.text).not.toContain("\n");
    }
  });

  it("drops a truncated slot without throwing", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:12.", KNOWN);
    expect(state.slots).toEqual([]);
    expect(dropped).toHaveLength(1);
  });

  it("keeps the rest of a string with a broken percent escape", () => {
    const { state, dropped } = decodeTeam("t=%E0%A4%A&s=101:100", KNOWN);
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

describe("each dropped part is a plain sentence with the player it names", () => {
  it("names the player when the part is about a known player", () => {
    const { dropped } = decodeTeam("t=1&s=101:100,101:200", KNOWN);
    expect(dropped).toEqual([
      { text: "A player is already placed, so this place was left out.", playerId: 101 },
    ]);
  });

  it("gives no player when the id is not in the data", () => {
    const { dropped } = decodeEra("p=101", KNOWN);
    expect(dropped).toEqual([
      { text: "The player is not in the data, so it was left out.", playerId: null },
    ]);
  });

  it("merges equal sentences into one", () => {
    const { dropped } = decodeTeam("t=1&f=1,2,3,4,5,6,7", KNOWN);
    expect(dropped).toEqual([
      { text: "The player is not in the data, so it was left out.", playerId: null },
    ]);
  });

  it("keeps at most five parts and ends with one sentence saying more were left out", () => {
    // Seven different kinds of fault: a team, two minute values, a cut slot, a malformed slot,
    // an unknown player, a repeated player and unknown floor players.
    const link = "t=99&s=101:600,102:-10,103:1:2,104:x,999:10,101:100,101:50&f=1,2,3,4,5,6,7";
    const { dropped } = decodeTeam(link, KNOWN);
    expect(dropped).toHaveLength(5);
    expect(dropped[4]).toEqual({
      text: "More parts of the link were left out.",
      playerId: null,
    });
    for (const part of dropped.slice(0, 4)) {
      expect(part.text).not.toMatch(/\b(101|102|999)\b/);
    }
  });

  it("says the season played and the season to move to", () => {
    const { dropped } = decodeEra("p=1001&from=1800-01&to=1700-02", KNOWN);
    expect(dropped).toEqual([
      { text: "The season played is not in the data, so it was left out.", playerId: null },
      {
        text: "The season to move to is not in the data, so it was left out.",
        playerId: null,
      },
    ]);
  });
});

describe("era players come from the era data", () => {
  it("accepts an era player who is not in players.json", () => {
    const { state, dropped } = decodeEra("p=1001", KNOWN);
    expect(state.player).toBe(1001);
    expect(dropped).toEqual([]);
  });

  it("drops a roster player who is not an era player", () => {
    const { state, dropped } = decodeEra("p=101", KNOWN);
    expect(state.player).toBeNull();
    expect(dropped).toHaveLength(1);
  });
});

describe("swaps and floors are checked against the team", () => {
  it("drops an incoming player who is the player going out", () => {
    const { state, dropped } = decodeSwap("t=1&s=101:100,102:100&o=101&i=101", KNOWN);
    expect(state.in).toBeNull();
    expect(dropped).toEqual([
      {
        text: "The player going out cannot also come in, so the incoming player was left out.",
        playerId: 101,
      },
    ]);
  });

  it("drops an incoming player who is already on the team", () => {
    const { state, dropped } = decodeSwap("t=1&s=101:100,102:100&o=101&i=102", KNOWN);
    expect(state.in).toBeNull();
    expect(dropped).toEqual([
      { text: "The incoming player is already on the team, so that player was left out.", playerId: 102 },
    ]);
  });

  it("keeps an incoming player who is not on the team", () => {
    const { state, dropped } = decodeSwap("t=1&s=101:100,102:100&o=101&i=110", KNOWN);
    expect(state.in).toBe(110);
    expect(dropped).toEqual([]);
  });

  it("drops a floor player who is not in the minutes when minutes are given", () => {
    const { state, dropped } = decodeTeam("t=1&s=101:100,102:100&f=101,110", KNOWN);
    expect(state.floor).toEqual([101]);
    expect(dropped).toEqual([
      {
        text: "A player on the floor is not in the team's minutes, so that player was left out.",
        playerId: 110,
      },
    ]);
  });

  it("keeps the floor when no minutes are given", () => {
    const { state, dropped } = decodeTeam("t=1&f=101,110", KNOWN);
    expect(state.floor).toEqual([101, 110]);
    expect(dropped).toEqual([]);
  });
});

describe("a trade cannot put the same team on both sides, and the seed has a limit", () => {
  it("drops the second side when both sides name the same team", () => {
    const { state, dropped } = decodeTrade("a=1&b=1&ao=101&bo=102", KNOWN);
    expect(state.b).toBeNull();
    expect(state.aOut).toEqual([101]);
    expect(state.bOut).toEqual([102]);
    expect(dropped).toEqual([
      {
        text: "Both sides of the trade cannot be the same team, so the second side was left out.",
        playerId: null,
      },
    ]);
  });

  it("falls back to the default seed when the seed is above the limit", () => {
    const { state, dropped } = decodeSim("h=1&seed=2147483648", KNOWN);
    expect(state.seed).toBe(42);
    expect(dropped).toEqual([
      {
        text: "The seed must be a whole number up to 2147483647, so the default was used.",
        playerId: null,
      },
    ]);
  });

  it("keeps a seed at the limit", () => {
    const { state, dropped } = decodeSim("h=1&seed=2147483647", KNOWN);
    expect(state.seed).toBe(2147483647);
    expect(dropped).toEqual([]);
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

/** Decoded slots keep the order and ids, total 240 and move no minute more than a tenth. */
function expectRoundTripKeeps240(decoded: Slot[], original: readonly Slot[]): void {
  expect(decoded.map((s) => s.playerId)).toEqual(original.map((s) => s.playerId));
  const total = decoded.reduce((acc, s) => acc + s.minutes, 0);
  expect(Math.abs(total - 240)).toBeLessThan(1e-9);
  decoded.forEach((s, i) => {
    expect(Math.abs(s.minutes - (original[i]?.minutes ?? Number.NaN))).toBeLessThanOrEqual(
      0.1 + 1e-9,
    );
  });
}

/** A tiny seeded generator, so the random inputs are the same on every run. */
function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled<T>(items: readonly T[], rand: () => number): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [out[i], out[j]] = [out[j] as T, out[i] as T];
  }
  return out;
}

function fixtureTeams(): TeamsFile {
  const path = fileURLToPath(new URL("../fixtures/data/teams.json", import.meta.url));
  return JSON.parse(readFileSync(path, "utf8")) as TeamsFile;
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
      expect(team.state.season === null || team.state.season === LINK_SEASON || KNOWN.seasons.has(team.state.season)).toBe(true);
      assertValidTeamSlots(team.state.slots);
      expect(team.state.floor.length).toBeLessThanOrEqual(5);

      const swap = decodeSwap(query, KNOWN);
      assertValidTeamSlots(swap.state.slots);

      const fit = decodeFit(query, KNOWN);
      expect(fit.state.player === null || KNOWN.players.has(fit.state.player)).toBe(true);

      const era = decodeEra(query, KNOWN);
      expect(era.state.player === null || KNOWN.eraPlayers.has(era.state.player)).toBe(true);
      for (const season of [era.state.from, era.state.to]) {
        expect(season === null || KNOWN.seasons.has(season)).toBe(true);
      }

      const sim = decodeSim(query, KNOWN);
      assertValidTeamSlots([...sim.state.home.slots]);
      assertValidTeamSlots([...sim.state.away.slots]);
      expect(Number.isInteger(sim.state.seed)).toBe(true);
      expect(sim.state.seed).toBeGreaterThanOrEqual(0);

      const season = decodeSeason(query, KNOWN);
      expect(season.state.team === null || KNOWN.teams.has(season.state.team)).toBe(true);
      expect(season.state.replaces === null || KNOWN.teams.has(season.state.replaces)).toBe(true);
      expect(season.state.in === null || KNOWN.seasons.has(season.state.in)).toBe(true);
      assertValidTeamSlots(season.state.slots);
      expect(season.state.floor.length).toBeLessThanOrEqual(5);

      const trade = decodeTrade(query, KNOWN);
      const outs = [...trade.state.aOut, ...trade.state.bOut];
      expect(new Set(outs).size).toBe(outs.length);
      assertValidTeamSlots(trade.state.minutes);
      for (const decoded of [team, swap, fit, era, sim, season, trade]) {
        expect(decoded.dropped.length).toBeLessThanOrEqual(5);
        for (const part of decoded.dropped) {
          expect(part.text.length).toBeGreaterThan(0);
        }
      }
    }
  });
});

describe("the year of a team", () => {
  const teamYear = { team: 2, season: "2023-24", slots: [slot(101, 30)], floor: [] };

  it("is written right after the team key", () => {
    expect(encodeTeam(teamYear)).toBe("t=2&y=2023-24&s=101:300");
  });

  it("is not written when no team is set, and decodes to no year", () => {
    const text = encodeTeam({ team: null, season: "2023-24", slots: [], floor: [] });
    expect(text).toBe("");
    expect(decodeTeam(text, KNOWN).state.season).toBeNull();
    expect(decodeTeam("y=2023-24", KNOWN)).toEqual({
      state: { team: null, season: null, slots: [], floor: [] },
      dropped: [],
    });
  });

  it("is not written when the season is null", () => {
    expect(encodeTeam({ ...teamYear, season: null })).toBe("t=2&s=101:300");
  });

  it("round-trips every year in the data", () => {
    for (const season of KNOWN.seasons) {
      const state = { ...teamYear, season };
      expect(decodeTeam(encodeTeam(state), KNOWN)).toEqual({ state, dropped: [] });
    }
  });

  it("decodes a link with a team and no year to 2025-26, the only season older links could mean", () => {
    expect(LINK_SEASON).toBe("2025-26");
    const { state, dropped } = decodeTeam("t=2&s=101:300", KNOWN);
    expect(state.season).toBe("2025-26");
    expect(dropped).toEqual([]);
  });

  it("treats an empty year as no year", () => {
    expect(decodeTeam("t=2&y=", KNOWN).state.season).toBe("2025-26");
  });

  it("drops a year the data does not have, says so in one sentence, and uses 2025-26", () => {
    const { state, dropped } = decodeTeam("t=2&y=1990-91&s=101:300", KNOWN);
    expect(state.season).toBe("2025-26");
    expect(state.slots).toEqual([slot(101, 30)]);
    expect(dropped).toEqual([
      { text: "The year in the link is not in the data, so 2025-26 was used.", playerId: null },
    ]);
  });

  it("drops a year cut short in the middle of the link", () => {
    const { state, dropped } = decodeTeam("t=2&y=2023-", KNOWN);
    expect(state.season).toBe("2025-26");
    expect(dropped).toHaveLength(1);
  });

  it("ignores a year given with no team, and reports nothing", () => {
    expect(decodeTeam("y=1990-91", KNOWN).dropped).toEqual([]);
  });
});

describe("the year of each side of the simulator", () => {
  it("writes each year right after its team, and keeps both sides apart", () => {
    const state: SimState = {
      home: { team: 1, season: "2010-11", slots: [slot(101, 30)] },
      away: { team: 2, season: "2023-24", slots: [slot(102, 25)] },
      seed: 42,
    };
    expect(encodeSim(state)).toBe("h=1&hy=2010-11&hs=101:300&a=2&ay=2023-24&as=102:250&seed=42");
    expect(decodeSim(encodeSim(state), KNOWN)).toEqual({ state, dropped: [] });
  });

  it("gives each side a year of 2025-26 when its link has none", () => {
    const { state, dropped } = decodeSim("h=1&a=2", KNOWN);
    expect(state.home.season).toBe("2025-26");
    expect(state.away.season).toBe("2025-26");
    expect(dropped).toEqual([]);
  });

  it("drops a year the data does not have on one side and keeps the other", () => {
    const { state, dropped } = decodeSim("h=1&hy=1990-91&a=2&ay=2010-11", KNOWN);
    expect(state.home.season).toBe("2025-26");
    expect(state.away.season).toBe("2010-11");
    expect(dropped).toEqual([
      { text: "The year in the link is not in the data, so 2025-26 was used.", playerId: null },
    ]);
  });

  it("keeps the same player on both sides when the two teams are from different years", () => {
    const text = "h=1&hy=2010-11&hs=101:300&a=2&ay=2023-24&as=101:250";
    const { state, dropped } = decodeSim(text, KNOWN);
    expect(state.home.slots).toEqual([slot(101, 30)]);
    expect(state.away.slots).toEqual([slot(101, 25)]);
    expect(dropped).toEqual([]);
  });
});

describe("the season simulator's link", () => {
  const state: SeasonState = {
    team: 1,
    season: "2010-11",
    slots: [slot(101, 30), slot(102, 18)],
    floor: [101],
    in: "2023-24",
    replaces: 2,
    seed: 42,
  };

  it("writes t, y, s, f, in, r and seed", () => {
    expect(encodeSeason(state)).toBe("t=1&y=2010-11&s=101:300,102:180&f=101&in=2023-24&r=2&seed=42");
  });

  it("round-trips a full state", () => {
    expect(decodeSeason(encodeSeason(state), KNOWN)).toEqual({ state, dropped: [] });
  });

  it("round-trips a blank state with the default seed", () => {
    const blank: SeasonState = {
      team: null,
      season: null,
      slots: [],
      floor: [],
      in: null,
      replaces: null,
      seed: 42,
    };
    expect(decodeSeason(encodeSeason(blank), KNOWN)).toEqual({ state: blank, dropped: [] });
  });

  it("decodes a team with no year to 2025-26", () => {
    expect(decodeSeason("t=1&s=101:300", KNOWN).state.season).toBe("2025-26");
  });

  it("drops a season to play that the data does not have", () => {
    const { state: decoded, dropped } = decodeSeason("t=1&in=1990-91", KNOWN);
    expect(decoded.in).toBeNull();
    expect(dropped).toEqual([
      { text: "The season to play is not in the data, so it was left out.", playerId: null },
    ]);
  });

  it("drops a team to replace that the data does not have, and keeps the rest", () => {
    const { state: decoded, dropped } = decodeSeason("t=1&in=2023-24&r=77", KNOWN);
    expect(decoded.replaces).toBeNull();
    expect(decoded.in).toBe("2023-24");
    expect(dropped).toEqual([
      { text: "The team to replace is not in the data, so it was left out.", playerId: null },
    ]);
  });

  it("drops a floor player who is not in the minutes, as on the team page", () => {
    const { state: decoded, dropped } = decodeSeason("t=1&s=101:300&f=101,102", KNOWN);
    expect(decoded.floor).toEqual([101]);
    expect(dropped).toHaveLength(1);
  });
});
