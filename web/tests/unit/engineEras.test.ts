/**
 * The engine's system-fit and era answers, over the real loaders and the fixture files (through a
 * fake network). Each answer is also checked against a direct call of the lib/model function.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

import { DATA_BASE, DataError, type DataIo, type DataLoaders, createDataLoaders } from "@/lib/data/load";
import {
  ERA_STATS,
  type EraIndex,
  type EraPlayersFile,
  type EraSeason,
  type FitFile,
  type Meta,
} from "@/lib/data/types";
import { createErasEngine } from "@/lib/engine/eras";
import type { Outcome, Problem } from "@/lib/results/types";
import { fitFactors } from "@/lib/model/fit";
import { scaleRowsToMinutes, translateSeason } from "@/lib/model/era";
import type { EraState, FitState } from "@/lib/state/url";
import golden from "../golden/engine_real.json";

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));
const REAL_DIR = process.env.SIMNBA_SITE_DATA;

/** Options of the fake network: replaced files, a gate every request waits for, and a failure. */
interface FixtureOptions {
  readonly dir?: string;
  readonly files?: Readonly<Record<string, unknown>>;
  readonly gate?: Promise<void>;
  readonly failFirst?: string;
  /** One file waits for `gate` once it is asked for; `requested` is called as it is asked for. */
  readonly hold?: { readonly file: string; readonly gate: Promise<void>; readonly requested: () => void };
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
      if (options.hold?.file === file) {
        options.hold.requested();
        await options.hold.gate;
      }
      if (file === options.failFirst && !failed.has(file)) {
        failed.add(file);
        throw new TypeError("Failed to fetch");
      }
      const replaced = options.files?.[file];
      if (replaced !== undefined) {
        return new Response(JSON.stringify(replaced), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      const path = `${dir}${file}`;
      if (!existsSync(path)) return new Response(null, { status: 404 });
      return new Response(new Uint8Array(readFileSync(path)), { status: 200 });
    },
  };
  return { data: createDataLoaders(io), requests };
}

function fixtureJson<T>(file: string): T {
  return JSON.parse(readFileSync(`${FIXTURE_DIR}${file}`, "utf8")) as T;
}

const FIT = fixtureJson<FitFile>("fit.json");
const ERA_INDEX = fixtureJson<EraIndex>("eras/index.json");
const ERA_PLAYERS = fixtureJson<EraPlayersFile>("eras/players.json");
const ERA_1995 = fixtureJson<EraSeason>("eras/1995-96.json");

/** The fixture meta with each page's tiers made different, so each answer shows its own. */
function tieredMeta(): Meta {
  const meta = fixtureJson<Meta>("meta.json");
  meta.provenance.projection.tiers = ["pbp"];
  meta.provenance.fit.tiers = ["shot zones"];
  meta.provenance.era.tiers = ["box"];
  return meta;
}

const NEVER = new Promise<void>(() => undefined);

function expectProblem<T>(outcome: Outcome<T>, problem: Problem): void {
  expect(outcome).toEqual({ ok: false, problem });
}

function valueOf<T>(outcome: Outcome<T>): T {
  if (!outcome.ok) throw new Error(`expected an answer, got ${JSON.stringify(outcome.problem)}`);
  return outcome.value;
}

/** A season file with one player taken out of every column. */
function withoutPlayer(season: EraSeason, playerId: number): EraSeason {
  const k = season.ids.indexOf(playerId);
  if (k < 0) throw new Error(`fixture season has no player ${playerId}`);
  const drop = <T>(values: readonly T[]): T[] => values.filter((_, i) => i !== k);
  const dropColumns = <T>(columns: Partial<Record<string, (T | null)[]>>): Record<string, (T | null)[]> =>
    Object.fromEntries(Object.entries(columns).map(([stat, values]) => [stat, drop(values ?? [])]));
  return {
    ...season,
    ids: drop(season.ids),
    names: drop(season.names),
    games: drop(season.games),
    gameMinutes: drop(season.gameMinutes),
    total: dropColumns(season.total),
    minutes: dropColumns(season.minutes),
    three: drop(season.three),
  } as EraSeason;
}

describe("the system fit answer", () => {
  const fitState = (overrides: Partial<FitState>): FitState => ({ player: 101, team: 1, ...overrides });

  it("is incomplete while the player or the team is not chosen", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const signal = new AbortController().signal;
    expectProblem(await engine.fit(fitState({ player: null }), signal), { kind: "incomplete" });
    expectProblem(await engine.fit(fitState({ team: null }), signal), { kind: "incomplete" });
  });

  it("names a player the data does not know", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const outcome = await engine.fit(fitState({ player: 9999 }), new AbortController().signal);
    expectProblem(outcome, { kind: "unknown_player", playerId: 9999 });
  });

  it("names a known player with no fit data as no_player_data", async () => {
    const fit = structuredClone(FIT);
    fit.players = fit.players.filter((p) => p.playerId !== 101);
    const { data } = fixtureData({ files: { "fit.json": fit } });
    const engine = createErasEngine(data);
    const outcome = await engine.fit(fitState({}), new AbortController().signal);
    expectProblem(outcome, { kind: "no_player_data", playerId: 101 });
  });

  it("throws a RangeError when the team is missing from fit.json: a broken export", async () => {
    const fit = structuredClone(FIT);
    fit.teams = fit.teams.filter((t) => t.teamId !== 1);
    const { data } = fixtureData({ files: { "fit.json": fit } });
    const engine = createErasEngine(data);
    await expect(engine.fit(fitState({}), new AbortController().signal)).rejects.toThrow(RangeError);
    await expect(engine.fit(fitState({}), new AbortController().signal)).rejects.toThrow(/team 1/);
  });

  it("equals a direct fitFactors call, with the fit tiers of its own meta", async () => {
    const { data } = fixtureData({ files: { "meta.json": tieredMeta() } });
    const engine = createErasEngine(data);
    const answer = valueOf(await engine.fit(fitState({}), new AbortController().signal));
    expect(answer.stats).toEqual(fitFactors(FIT, 101, 1));
    expect(answer.tiers).toEqual(["shot zones"]);
  });

  it("names no_player_data before an unknown team", async () => {
    const fit = structuredClone(FIT);
    fit.players = fit.players.filter((p) => p.playerId !== 101);
    const { data } = fixtureData({ files: { "fit.json": fit } });
    const engine = createErasEngine(data);
    const outcome = await engine.fit(fitState({ team: 9 }), new AbortController().signal);
    expectProblem(outcome, { kind: "no_player_data", playerId: 101 });
  });

  it("names an unknown player before a missing fit entry", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const outcome = await engine.fit(fitState({ player: 9999, team: 9 }), new AbortController().signal);
    expectProblem(outcome, { kind: "unknown_player", playerId: 9999 });
  });

  it("rejects with an AbortError while loading, without a calculation", async () => {
    const { data } = fixtureData({ gate: NEVER });
    const engine = createErasEngine(data);
    const controller = new AbortController();
    const question = engine.fit(fitState({}), controller.signal);
    controller.abort();
    await expect(question).rejects.toMatchObject({ name: "AbortError" });
  }, 1000);

  it("removes its abort listener once the answer is given", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const controller = new AbortController();
    const remove = vi.spyOn(controller.signal, "removeEventListener");
    await engine.fit(fitState({}), controller.signal);
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
  });

  it("a file that fails is a DataError, and the next question succeeds", async () => {
    const { data } = fixtureData({ failFirst: "fit.json" });
    const engine = createErasEngine(data);
    const signal = new AbortController().signal;
    await expect(engine.fit(fitState({}), signal)).rejects.toBeInstanceOf(DataError);
    expect(valueOf(await engine.fit(fitState({}), signal)).stats.length).toBeGreaterThan(0);
  });
});

describe("the era answer", () => {
  const eraState = (overrides: Partial<EraState>): EraState => ({
    player: 1001,
    from: "1995-96",
    to: "2023-24",
    ...overrides,
  });

  it("is incomplete while the player, the start or the target is not chosen", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const signal = new AbortController().signal;
    expectProblem(await engine.era(eraState({ player: null }), signal), { kind: "incomplete" });
    expectProblem(await engine.era(eraState({ from: null }), signal), { kind: "incomplete" });
    expectProblem(await engine.era(eraState({ to: null }), signal), { kind: "incomplete" });
  });

  it("names a player the era data does not know", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const outcome = await engine.era(eraState({ player: 9999 }), new AbortController().signal);
    expectProblem(outcome, { kind: "unknown_player", playerId: 9999 });
  });

  it("throws a RangeError for a season that is not in the index, before any file is asked for", async () => {
    const { data, requests } = fixtureData();
    const engine = createErasEngine(data);
    const signal = new AbortController().signal;
    await expect(engine.era(eraState({ from: "1900-01" }), signal)).rejects.toThrow(RangeError);
    await expect(engine.era(eraState({ to: "1900-01" }), signal)).rejects.toThrow(RangeError);
    expect(requests).not.toContain("eras/1900-01.json");
  });

  it("names did_not_play for a start season the player is not in, and fetches no season file", async () => {
    const players = structuredClone(ERA_PLAYERS);
    const target = players.players.find((p) => p.id === 1001);
    if (target === undefined) throw new Error("fixture has no player 1001");
    target.seasons = [1, 2];
    const { data, requests } = fixtureData({ files: { "eras/players.json": players } });
    const engine = createErasEngine(data);
    const outcome = await engine.era(eraState({}), new AbortController().signal);
    expectProblem(outcome, { kind: "did_not_play", playerId: 1001, season: "1995-96" });
    expect(requests).not.toContain("eras/1995-96.json");
  });

  it("names did_not_play when the season file does not list the player the index says the player played", async () => {
    const season = withoutPlayer(ERA_1995, 1001);
    const { data } = fixtureData({ files: { "eras/1995-96.json": season } });
    const engine = createErasEngine(data);
    const outcome = await engine.era(eraState({}), new AbortController().signal);
    expectProblem(outcome, { kind: "did_not_play", playerId: 1001, season: "1995-96" });
  });

  it("equals a direct translateSeason call scaled to the minutes per game, with the era tiers of its own meta", async () => {
    const { data } = fixtureData({ files: { "meta.json": tieredMeta() } });
    const engine = createErasEngine(data);
    const answer = valueOf(await engine.era(eraState({}), new AbortController().signal));
    const k = ERA_1995.ids.indexOf(1001);
    const perGame = (ERA_1995.gameMinutes[k] ?? NaN) / (ERA_1995.games[k] ?? NaN);
    expect(answer.minutesPerGame).toBeCloseTo(perGame, 12);
    expect(answer.rows).toEqual(
      scaleRowsToMinutes(translateSeason(ERA_1995, 1001, "2023-24", ERA_INDEX) ?? [], perGame),
    );
    expect(answer.tiers).toEqual(["box"]);
  });

  it("gives the player's minutes per game in the start season, not per 36", async () => {
    const { data } = fixtureData();
    const answer = valueOf(
      await createErasEngine(data).era(eraState({}), new AbortController().signal),
    );
    const k = ERA_1995.ids.indexOf(1001);
    expect(answer.minutesPerGame).toBeCloseTo(
      (ERA_1995.gameMinutes[k] ?? NaN) / (ERA_1995.games[k] ?? NaN),
      12,
    );
    expect(answer.minutesPerGame).toBeGreaterThan(0);
  });

  it("scales Then to per game: the per 36 rate times minutes per game over 36", async () => {
    const { data } = fixtureData();
    const answer = valueOf(
      await createErasEngine(data).era(eraState({}), new AbortController().signal),
    );
    const pts = answer.rows.find((row) => row.stat === "pts");
    const k = ERA_1995.ids.indexOf(1001);
    const per36 = (36 * (ERA_1995.total.pts?.[k] ?? NaN)) / (ERA_1995.minutes.pts?.[k] ?? NaN);
    expect(pts?.then).toBeCloseTo((per36 * answer.minutesPerGame) / 36, 9);
  });

  it("aborting while only the season file is loading rejects with an AbortError", async () => {
    let requested: () => void = () => undefined;
    const reached = new Promise<void>((resolve) => {
      requested = resolve;
    });
    const { data } = fixtureData({ hold: { file: "eras/1995-96.json", gate: NEVER, requested } });
    const engine = createErasEngine(data);
    const controller = new AbortController();
    const question = engine.era(eraState({}), controller.signal);
    await reached;
    controller.abort();
    await expect(question).rejects.toMatchObject({ name: "AbortError" });
  }, 1000);

  it("gives one row per era stat, then the three-point percentage", async () => {
    const { data } = fixtureData();
    const engine = createErasEngine(data);
    const answer = valueOf(await engine.era(eraState({}), new AbortController().signal));
    expect(answer.rows.map((row) => row.stat)).toEqual([...ERA_STATS, "fg3_pct"]);
  });

  it("rejects with an AbortError while loading, without a calculation", async () => {
    const { data } = fixtureData({ gate: NEVER });
    const engine = createErasEngine(data);
    const controller = new AbortController();
    const question = engine.era(eraState({}), controller.signal);
    controller.abort();
    await expect(question).rejects.toMatchObject({ name: "AbortError" });
  }, 1000);

  it("aborting one question leaves another that waits for the same file untouched", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { data, requests } = fixtureData({ gate });
    const engine = createErasEngine(data);
    const dropped = new AbortController();
    const kept = new AbortController();
    const first = engine.era(eraState({}), dropped.signal);
    const second = engine.era(eraState({}), kept.signal);
    dropped.abort();
    release();
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    expect(valueOf(await second).rows.length).toBe(ERA_STATS.length + 1);
    expect(requests.filter((file) => file === "eras/players.json")).toHaveLength(1);
  }, 1000);

  it("a file that fails is a DataError, and the next question that asks for it succeeds", async () => {
    const { data } = fixtureData({ failFirst: "eras/1995-96.json" });
    const engine = createErasEngine(data);
    const signal = new AbortController().signal;
    await expect(engine.era(eraState({}), signal)).rejects.toBeInstanceOf(DataError);
    expect(valueOf(await engine.era(eraState({}), signal)).rows.length).toBe(ERA_STATS.length + 1);
  });
});

/**
 * The real export, when SIMNBA_SITE_DATA names its folder: Michael Jordan's eleven stats against
 * the Python era regression (golden/engine_real.json).
 */
describe.skipIf(REAL_DIR === undefined)("the real export, era", () => {
  it("gives Michael Jordan the Python translated point and range for all eleven stats, to 0.1", async () => {
    const { data } = fixtureData({ dir: `${REAL_DIR ?? ""}/` });
    const answer = valueOf(
      await createErasEngine(data).era(
        { player: golden.jordan.playerId, from: golden.jordan.from, to: golden.jordan.to },
        new AbortController().signal,
      ),
    );
    // The golden rates are per 36; the site shows them per game at the player's minutes.
    // Jordan's 1995-96 in the game logs: 3,090 minutes in 82 games.
    expect(answer.minutesPerGame).toBeCloseTo(3090 / 82, 6);
    const factor = answer.minutesPerGame / 36;
    for (const expected of golden.jordan.rows) {
      const row = answer.rows.find((r) => r.stat === expected.stat);
      if (row === undefined || row.translated === null) throw new Error(`no row for ${expected.stat}`);
      expect(Math.abs(row.translated.point - expected.point * factor), expected.stat).toBeLessThan(0.1);
      expect(Math.abs(row.translated.lo - expected.lo * factor), expected.stat).toBeLessThan(0.1);
      expect(Math.abs(row.translated.hi - expected.hi * factor), expected.stat).toBeLessThan(0.1);
    }
  });
});
