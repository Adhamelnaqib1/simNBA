/**
 * The engine's team and swap answers, over the real loaders and the fixture files (through a fake
 * network). The numbers that matter are worked out by hand in the comments; the rest are checked
 * against a direct call of the lib/model functions.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

import { createTeamEngine } from "@/lib/engine/team";
import {
  DATA_BASE,
  DataError,
  type DataIo,
  type DataLoaders,
  type Draws,
  createDataLoaders,
} from "@/lib/data/load";
import type { League, Meta, PlayersFile, Slot, TeamsFile } from "@/lib/data/types";
import { changeBetween, projectTeam, type RatingTable } from "@/lib/model/project";
import { usageOfFive } from "@/lib/model/usage";
import { replaceSlots } from "@/lib/state/minutes";
import type { Outcome, Problem } from "@/lib/results/types";
import type { SwapState, TeamState } from "@/lib/state/url";
import golden from "../golden/engine_real.json";

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));
const REAL_DIR = process.env.SIMNBA_SITE_DATA;

/** Options of the fake network: replaced files, a gate every request waits for, and a failure. */
interface FixtureOptions {
  readonly dir?: string;
  readonly files?: Readonly<Record<string, unknown>>;
  readonly gate?: Promise<void>;
  readonly failFirst?: string;
}

interface Fixture {
  readonly data: DataLoaders;
  /** Every file asked for, in order, without the data folder's name. */
  readonly requests: string[];
}

/** Loaders over the fixture files, with the requests they make recorded. */
function fixtureData(options: FixtureOptions = {}): Fixture {
  const requests: string[] = [];
  const failed = new Set<string>();
  const dir = options.dir ?? FIXTURE_DIR;
  const io: DataIo = {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      requests.push(file);
      if (options.gate !== undefined) await options.gate;
      if (file === options.failFirst && !failed.has(file)) {
        failed.add(file);
        throw new TypeError("Failed to fetch");
      }
      const replaced = options.files?.[file];
      if (replaced !== undefined) return jsonResponse(JSON.stringify(replaced));
      const path = `${dir}${file}`;
      if (!existsSync(path)) return new Response(null, { status: 404 });
      const bytes = new Uint8Array(readFileSync(path));
      return new Response(bytes, { status: 200 });
    },
  };
  return { data: createDataLoaders(io), requests };
}

function jsonResponse(text: string): Response {
  return new Response(text, { status: 200, headers: { "content-type": "application/json" } });
}

/** The fixture files, read as the loaders read them. */
function fixtureJson<T>(file: string): T {
  return JSON.parse(readFileSync(`${FIXTURE_DIR}${file}`, "utf8")) as T;
}

const PLAYERS = fixtureJson<PlayersFile>("players.json");
const LEAGUE = fixtureJson<League>("league.json");

/** The fixture meta with each page's tiers made different, so each answer shows its own. */
function tieredMeta(): Meta {
  const meta = fixtureJson<Meta>("meta.json");
  meta.provenance.projection.tiers = ["pbp"];
  meta.provenance.fit.tiers = ["shot zones"];
  meta.provenance.era.tiers = ["box"];
  return meta;
}

function slotsOf(ids: readonly number[], minutes = 48): Slot[] {
  return ids.map((playerId) => ({ playerId, minutes }));
}

/** Players 101 to 105, all rated, each on the floor for a full 48 minutes. */
const FIVE = [101, 102, 103, 104, 105];

function teamState(slots: Slot[], floor: number[] = []): TeamState {
  return { team: 1, season: null, slots, floor };
}

function swapState(overrides: Partial<SwapState>): SwapState {
  return { team: 1, slots: slotsOf(FIVE), out: null, in: null, ...overrides };
}

/** The table the engine builds from the fixture files, for the direct calls. */
function tableOf(players: PlayersFile, draws: Draws): RatingTable {
  return { players: new Map(players.players.map((p) => [p.id, p])), draws };
}

async function directTable(data: DataLoaders): Promise<RatingTable> {
  return tableOf(await data.loadPlayers(), await data.loadDraws());
}

function expectProblem<T>(outcome: Outcome<T>, problem: Problem): void {
  expect(outcome).toEqual({ ok: false, problem });
}

function valueOf<T>(outcome: Outcome<T>): T {
  if (!outcome.ok) throw new Error(`expected an answer, got ${JSON.stringify(outcome.problem)}`);
  return outcome.value;
}

const NEVER = new Promise<void>(() => undefined);

describe("the team answer", () => {
  it("is incomplete while no team is chosen and no slots are given", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.team({ team: null, season: null, slots: [], floor: [] }, new AbortController().signal);
    expectProblem(outcome, { kind: "incomplete" });
  });

  it("names the first slots problem: an unknown player before a duplicate", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = [...slotsOf([9999]), ...slotsOf([101, 101, 102, 103], 48)];
    const outcome = await engine.team(teamState(slots), new AbortController().signal);
    expectProblem(outcome, { kind: "unknown_player", playerId: 9999 });
  });

  it("names a duplicate before a minutes fault", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = [...slotsOf([101, 101], 60), ...slotsOf([102, 103, 104], 48)];
    const outcome = await engine.team(teamState(slots), new AbortController().signal);
    expectProblem(outcome, { kind: "duplicate_player", playerId: 101 });
  });

  it("names a player with minutes over 48 before a total that is wrong", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = [{ playerId: 101, minutes: 60 }, ...slotsOf([102, 103, 104, 105], 10)];
    const outcome = await engine.team(teamState(slots), new AbortController().signal);
    expectProblem(outcome, { kind: "minutes_player", playerId: 101, minutes: 60 });
  });

  it("names too few players before the total", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = [...slotsOf([101, 102, 103, 104], 48), { playerId: 105, minutes: 0 }];
    const outcome = await engine.team(teamState(slots), new AbortController().signal);
    expectProblem(outcome, { kind: "too_few_players", count: 4 });
  });

  it("names a total that is not 240", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.team(teamState(slotsOf(FIVE, 47)), new AbortController().signal);
    expectProblem(outcome, { kind: "minutes_total", total: 235 });
  });

  it("gives the hand-worked ratings for five players at 48 minutes", async () => {
    // Base = level 113.5 + home 2.6 / 2 = 114.8.
    // sum o = 0.802 - 0.787 - 0.193 + 0.753 - 2.242 = -1.667; sum d = 0.788 + 0.478 + 1.037 +
    // 1.304 - 1.276 = 2.331 (each share is 48 / 48 = 1).
    // ortg = 114.8 - 1.667 - dBar 1.09 = 112.043; drtg = 114.8 + oBar 1.12 - 2.331 = 113.589.
    // net = 112.043 - 113.589 = -1.546.
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const answer = valueOf(await engine.team(teamState(slotsOf(FIVE)), new AbortController().signal));
    expect(answer.ratings.ortg.point).toBeCloseTo(112.043, 9);
    expect(answer.ratings.drtg.point).toBeCloseTo(113.589, 9);
    expect(answer.ratings.net.point).toBeCloseTo(-1.546, 9);
  });

  it("matches a direct projectTeam call on the same files", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = slotsOf(FIVE);
    const answer = valueOf(await engine.team(teamState(slots), new AbortController().signal));
    const direct = projectTeam(slots, await directTable(data), await data.loadLeague());
    expect(answer.ratings).toEqual(direct);
  });

  it("gives each player their own impact, and null for an unrated player", async () => {
    // 108 is in the fixture roster without a rating; 101 is rated.
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = [...slotsOf([101, 102, 103, 104], 48), { playerId: 108, minutes: 48 }];
    const answer = valueOf(await engine.team(teamState(slots), new AbortController().signal));
    expect(answer.players.map((p) => p.playerId)).toEqual([101, 102, 103, 104, 108]);
    // Player 101: o 0.802 + d 0.788 = 1.59 (the point impact, the sum of the two effects).
    expect(answer.players[0]?.impact?.point).toBeCloseTo(1.59, 9);
    expect(answer.players[4]?.impact).toBeNull();
  });

  it("names the tiers of the projection's own meta, not another page's", async () => {
    const { data } = fixtureData({ files: { "meta.json": tieredMeta() } });
    const engine = createTeamEngine(data);
    const answer = valueOf(await engine.team(teamState(slotsOf(FIVE)), new AbortController().signal));
    expect(answer.tiers).toEqual(["pbp"]);
  });

  describe("box scores are named for the newest season only", () => {
    // teams.json holds the newest season: its minutes come from box scores, older seasons' do not.
    const NEWEST = "2026-27";
    const newestTeams = { ...fixtureJson<TeamsFile>("teams.json"), season: NEWEST };

    it("names box scores after the projection's own tiers for a team of the newest season", async () => {
      const { data } = fixtureData({ files: { "meta.json": tieredMeta(), "teams.json": newestTeams } });
      const engine = createTeamEngine(data);
      const state = { ...teamState(slotsOf(FIVE)), season: NEWEST };
      const answer = valueOf(await engine.team(state, new AbortController().signal));
      expect(answer.tiers).toEqual(["pbp", "box"]);
    });

    it("leaves an older season's team with the projection's own tiers", async () => {
      const { data } = fixtureData({ files: { "meta.json": tieredMeta(), "teams.json": newestTeams } });
      const engine = createTeamEngine(data);
      const state = { ...teamState(slotsOf(FIVE)), season: "2025-26" };
      const answer = valueOf(await engine.team(state, new AbortController().signal));
      expect(answer.tiers).toEqual(["pbp"]);
    });

    it("names box scores once when the projection's tiers already name them", async () => {
      const meta = tieredMeta();
      meta.provenance.projection.tiers = ["pbp", "box"];
      const { data } = fixtureData({ files: { "meta.json": meta, "teams.json": newestTeams } });
      const engine = createTeamEngine(data);
      const state = { ...teamState(slotsOf(FIVE)), season: NEWEST };
      const answer = valueOf(await engine.team(state, new AbortController().signal));
      expect(answer.tiers).toEqual(["pbp", "box"]);
    });
  });

  describe("fiveUsage", () => {
    it("is null when fewer than five are on the floor", async () => {
      const { data } = fixtureData();
      const engine = createTeamEngine(data);
      const answer = valueOf(
        await engine.team(teamState(slotsOf(FIVE), [101, 102, 103, 104]), new AbortController().signal),
      );
      expect(answer.fiveUsage).toBeNull();
    });

    it("is null when a floor player is repeated, so the five are not five different players", async () => {
      const { data } = fixtureData();
      const engine = createTeamEngine(data);
      const floor = [101, 101, 102, 103, 104];
      const answer = valueOf(
        await engine.team(teamState(slotsOf(FIVE), floor), new AbortController().signal),
      );
      expect(answer.fiveUsage).toBeNull();
    });

    it("is null when a floor player is not in the slots", async () => {
      const { data } = fixtureData();
      const engine = createTeamEngine(data);
      const floor = [101, 102, 103, 104, 106];
      const answer = valueOf(
        await engine.team(teamState(slotsOf(FIVE), floor), new AbortController().signal),
      );
      expect(answer.fiveUsage).toBeNull();
    });

    it("is null, not an error, when a floor player has no usage on file", async () => {
      const players = structuredClone(PLAYERS);
      const target = players.players.find((p) => p.id === 102);
      if (target === undefined) throw new Error("fixture has no player 102");
      target.usg = null;
      const { data } = fixtureData({ files: { "players.json": players } });
      const engine = createTeamEngine(data);
      const answer = valueOf(
        await engine.team(teamState(slotsOf(FIVE), FIVE), new AbortController().signal),
      );
      expect(answer.fiveUsage).toBeNull();
    });

    it("is null, not an error, when the five have no usage at all", async () => {
      const players = structuredClone(PLAYERS);
      for (const p of players.players) if (FIVE.includes(p.id)) p.usg = 0;
      const { data } = fixtureData({ files: { "players.json": players } });
      const engine = createTeamEngine(data);
      const answer = valueOf(
        await engine.team(teamState(slotsOf(FIVE), FIVE), new AbortController().signal),
      );
      expect(answer.fiveUsage).toBeNull();
    });

    it("equals usageOfFive on the five's usage and shot shares", async () => {
      const { data } = fixtureData();
      const engine = createTeamEngine(data);
      const answer = valueOf(
        await engine.team(teamState(slotsOf(FIVE), FIVE), new AbortController().signal),
      );
      const five = FIVE.map((id) => {
        const p = PLAYERS.players.find((x) => x.id === id);
        return { usg: p?.usg ?? null, shot: p?.shot ?? null };
      });
      expect(answer.fiveUsage).toEqual(usageOfFive(LEAGUE.usage, five));
      // Usage of the five: 0.145 + 0.2642 + 0.151 + 0.2991 + 0.132 = 0.9913, not 1.
      expect(answer.fiveUsage?.total).toBeCloseTo(0.9913, 9);
    });
  });
});

describe("the swap answer", () => {
  it("is incomplete while nothing is chosen", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.swap(
      { team: null, slots: [], out: null, in: null },
      new AbortController().signal,
    );
    expectProblem(outcome, { kind: "incomplete" });
  });

  it("is incomplete while the player out or the player in is not chosen", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const signal = new AbortController().signal;
    expectProblem(await engine.swap(swapState({ out: 105, in: null }), signal), { kind: "incomplete" });
    expectProblem(await engine.swap(swapState({ out: null, in: 108 }), signal), { kind: "incomplete" });
  });

  it("names a slots problem before the choice of players", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = slotsOf(FIVE, 47);
    const outcome = await engine.swap(swapState({ slots, out: 105, in: 108 }), new AbortController().signal);
    expectProblem(outcome, { kind: "minutes_total", total: 235 });
  });

  it("names a player out who is not on the team", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.swap(
      swapState({ out: 106, in: 108 }),
      new AbortController().signal,
    );
    expectProblem(outcome, { kind: "unknown_player", playerId: 106 });
  });

  it("names a player in who is not known", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.swap(swapState({ out: 105, in: 9999 }), new AbortController().signal);
    expectProblem(outcome, { kind: "unknown_player", playerId: 9999 });
  });

  it("names a player in who is already on the team", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.swap(swapState({ out: 105, in: 102 }), new AbortController().signal);
    expectProblem(outcome, { kind: "duplicate_player", playerId: 102 });
  });

  it("names the minutes total before an unknown player out and in together", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.swap(
      swapState({ slots: slotsOf(FIVE, 47), out: 106, in: 9999 }),
      new AbortController().signal,
    );
    expectProblem(outcome, { kind: "minutes_total", total: 235 });
  });

  it("names the player out before the player in when both are unknown to the team", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const outcome = await engine.swap(
      swapState({ out: 106, in: 9999 }),
      new AbortController().signal,
    );
    expectProblem(outcome, { kind: "unknown_player", playerId: 106 });
  });

  it("names an unrated player who goes out as unrated", async () => {
    // 108 is unrated and has 48 minutes, so the player is on the before roster and leaves; 105 joins.
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = slotsOf([101, 102, 103, 104, 108]);
    const answer = valueOf(
      await engine.swap(swapState({ slots, out: 108, in: 105 }), new AbortController().signal),
    );
    expect(answer.unrated).toEqual([108]);
  });

  it("gives the change of the swap: after minus before, with the hand-worked numbers", async () => {
    // Before: net -1.546 (see the team answer). After 108 takes 105's 48 minutes and counts as 0:
    // sum o = 0.575, sum d = 3.607. ortg = 114.8 + 0.575 - 1.09 = 114.285; drtg = 115.92 - 3.607 =
    // 112.313; net = 1.972. Change: net +3.518, ortg +2.242, drtg -1.276.
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const answer = valueOf(
      await engine.swap(swapState({ out: 105, in: 108 }), new AbortController().signal),
    );
    expect(answer.before.net.point).toBeCloseTo(-1.546, 9);
    expect(answer.after.net.point).toBeCloseTo(1.972, 9);
    expect(answer.change.net.point).toBeCloseTo(3.518, 9);
    expect(answer.change.ortg.point).toBeCloseTo(2.242, 9);
    expect(answer.change.drtg.point).toBeCloseTo(-1.276, 9);
    expect(answer.change.net.point).toBeCloseTo(answer.after.net.point - answer.before.net.point, 12);
  });

  it("matches the direct calls: replaceSlots, projectTeam and changeBetween", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = slotsOf(FIVE);
    const answer = valueOf(
      await engine.swap(swapState({ out: 105, in: 108 }), new AbortController().signal),
    );
    const after = replaceSlots(slots, [105], [108]).slots;
    const table = await directTable(data);
    const league = await data.loadLeague();
    expect(answer.before).toEqual(projectTeam(slots, table, league));
    expect(answer.after).toEqual(projectTeam(after, table, league));
    expect(answer.change).toEqual(changeBetween(slots, after, table, league));
  });

  it("lists unrated players of either roster once, in roster order, incoming last", async () => {
    // Roster: 101 to 104 and 108 (unrated), 48 each. 101 goes out for 119 (unrated, incoming).
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = slotsOf([101, 102, 103, 104, 108]);
    const answer = valueOf(
      await engine.swap(swapState({ slots, out: 101, in: 119 }), new AbortController().signal),
    );
    expect(answer.unrated).toEqual([108, 119]);
  });

  it("does not list an unrated player with no minutes", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const slots = [...slotsOf([101, 102, 103, 104, 108]), { playerId: 119, minutes: 0 }];
    const answer = valueOf(
      await engine.swap(swapState({ slots, out: 104, in: 105 }), new AbortController().signal),
    );
    expect(answer.unrated).toEqual([108]);
  });

  it("swapping A for B and back gives a change of the opposite sign", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const signal = new AbortController().signal;
    const there = valueOf(await engine.swap(swapState({ out: 105, in: 108 }), signal));
    const afterSlots = replaceSlots(slotsOf(FIVE), [105], [108]).slots;
    const back = valueOf(
      await engine.swap(swapState({ slots: afterSlots, out: 108, in: 105 }), signal),
    );
    expect(back.change.net.point).toBeCloseTo(-there.change.net.point, 9);
    expect(back.change.ortg.point).toBeCloseTo(-there.change.ortg.point, 9);
    expect(back.change.drtg.point).toBeCloseTo(-there.change.drtg.point, 9);
  });

  it("names the tiers of the projection's own meta on a swap too, and box scores for the newest season", async () => {
    // A swap is always on the roster of teams.json's season, so the fixture's 2025-26 counts as newest.
    const { data } = fixtureData({ files: { "meta.json": tieredMeta() } });
    const engine = createTeamEngine(data);
    const answer = valueOf(
      await engine.swap(swapState({ out: 105, in: 108 }), new AbortController().signal),
    );
    expect(answer.tiers).toEqual(["pbp", "box"]);
  });
});

describe("abort and loading", () => {
  it("rejects with an AbortError, without loading anything, when the signal is already aborted", async () => {
    const { data, requests } = fixtureData();
    const engine = createTeamEngine(data);
    const controller = new AbortController();
    controller.abort();
    await expect(engine.team(teamState(slotsOf(FIVE)), controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
    expect(requests).toEqual([]);
  }, 1000);

  it("rejects with an AbortError while the files are still loading, and never answers", async () => {
    const { data } = fixtureData({ gate: NEVER });
    const engine = createTeamEngine(data);
    const controller = new AbortController();
    const question = engine.team(teamState(slotsOf(FIVE)), controller.signal);
    controller.abort();
    await expect(question).rejects.toMatchObject({ name: "AbortError" });
  }, 1000);

  it("removes its abort listener once the answer is given", async () => {
    const { data } = fixtureData();
    const engine = createTeamEngine(data);
    const controller = new AbortController();
    const remove = vi.spyOn(controller.signal, "removeEventListener");
    await engine.team(teamState(slotsOf(FIVE)), controller.signal);
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
  }, 1000);

  it("aborting one question leaves another that waits for the same file untouched", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { data, requests } = fixtureData({ gate });
    const engine = createTeamEngine(data);
    const dropped = new AbortController();
    const kept = new AbortController();
    const first = engine.team(teamState(slotsOf(FIVE)), dropped.signal);
    const second = engine.team(teamState(slotsOf(FIVE)), kept.signal);
    dropped.abort();
    release();
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    const answer = valueOf(await second);
    expect(answer.ratings.net.point).toBeCloseTo(-1.546, 9);
    expect(requests.filter((file) => file === "players.json")).toHaveLength(1);
  }, 1000);

  it("a file that fails is a DataError, and the next question that asks for it succeeds", async () => {
    const { data } = fixtureData({ failFirst: "players.json" });
    const engine = createTeamEngine(data);
    const signal = new AbortController().signal;
    await expect(engine.team(teamState(slotsOf(FIVE)), signal)).rejects.toBeInstanceOf(DataError);
    const answer = valueOf(await engine.team(teamState(slotsOf(FIVE)), signal));
    expect(answer.ratings.net.point).toBeCloseTo(-1.546, 9);
  }, 1000);
});

/**
 * The real export, when SIMNBA_SITE_DATA names its folder. The expected numbers are in
 * golden/engine_real.json, written from the Python outputs (see its source field).
 */
describe.skipIf(REAL_DIR === undefined)("the real export", () => {
  const real = (): Fixture => fixtureData({ dir: `${REAL_DIR ?? ""}/` });
  const signal = (): AbortSignal => new AbortController().signal;

  it("gives Oklahoma City the Python projection's net, ortg and drtg to 0.1", async () => {
    const { data } = real();
    // The golden is the 2025-26 roster; teams.json now holds the 2026-27 rosters.
    const teams = (await data.loadSeason("2025-26")).teams;
    const okc = teams.find((t) => t.id === golden.oklahomaCity.teamId);
    if (okc === undefined) throw new Error("the 2025-26 export has no Oklahoma City");
    const answer = valueOf(
      await createTeamEngine(data).team(teamState(okc.roster), signal()),
    );
    expect(Math.abs(answer.ratings.net.point - golden.oklahomaCity.net)).toBeLessThan(0.1);
    expect(Math.abs(answer.ratings.ortg.point - golden.oklahomaCity.ortg)).toBeLessThan(0.1);
    expect(Math.abs(answer.ratings.drtg.point - golden.oklahomaCity.drtg)).toBeLessThan(0.1);
  });

  it("answers all 30 teams without a problem, with finite numbers, and swaps on each", async () => {
    const { data } = real();
    const engine = createTeamEngine(data);
    const teams = (await data.loadTeams()).teams;
    const players = (await data.loadPlayers()).players;
    expect(teams).toHaveLength(30);
    for (const team of teams) {
      const answer = valueOf(await engine.team(teamState(team.roster), signal()));
      for (const r of [answer.ratings.net, answer.ratings.ortg, answer.ratings.drtg]) {
        expect(Number.isFinite(r.point) && Number.isFinite(r.lo) && Number.isFinite(r.hi)).toBe(true);
      }
      const out = team.roster[0]?.playerId;
      const incoming = players.find((p) => !team.roster.some((s) => s.playerId === p.id));
      if (out === undefined || incoming === undefined) throw new Error(`no swap for team ${team.id}`);
      const swap = valueOf(
        await engine.swap(
          swapState({ slots: team.roster, out, in: incoming.id }),
          signal(),
        ),
      );
      for (const r of [swap.change.net, swap.change.ortg, swap.change.drtg]) {
        expect(Number.isFinite(r.point) && Number.isFinite(r.lo) && Number.isFinite(r.hi)).toBe(true);
        expect(r.lo).toBeLessThanOrEqual(r.hi);
      }
    }
  }, 30_000);
});
