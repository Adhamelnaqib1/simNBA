import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { createDataLoaders, DataError, type DataIo } from "@/lib/data/load";
import { CONTRACT_VERSION } from "@/lib/data/types";

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));
const BASE = "/data/";

/** Overrides map a file name to its body; null answers 404. */
type Override = string | ArrayBuffer | null;

function fixtureIo(overrides: Record<string, Override> = {}, requests: string[] = []): DataIo {
  return {
    fetch: (url) => {
      const file = url.slice(BASE.length);
      requests.push(file);
      let body: Override;
      if (file in overrides) {
        body = overrides[file] ?? null;
      } else if (existsSync(FIXTURE_DIR + file)) {
        body = toArrayBuffer(readFileSync(FIXTURE_DIR + file));
      } else {
        body = null;
      }
      const status = body === null ? 404 : 200;
      return Promise.resolve(new Response(body, { status }));
    },
  };
}

function toArrayBuffer(bytes: Buffer): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

function fixtureText(file: string): string {
  return readFileSync(FIXTURE_DIR + file, "utf8");
}

function fixtureRecord(file: string): Record<string, unknown> {
  const value: unknown = JSON.parse(fixtureText(file));
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${file} is not an object`);
  }
  return { ...value };
}

async function errorOf(promise: Promise<unknown>): Promise<DataError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof DataError) return error;
    throw error;
  }
  throw new Error("expected the load to fail");
}

describe("fixture files load through their guards", () => {
  it("loads every file of the fixture data set", async () => {
    const loaders = createDataLoaders(fixtureIo());
    const meta = await loaders.loadMeta();
    expect(meta.version).toBe(CONTRACT_VERSION);
    expect((await loaders.loadPlayers()).players).toHaveLength(43);
    expect((await loaders.loadTeams()).teams).toHaveLength(4);
    expect((await loaders.loadField()).seasons).toHaveLength(120);
    expect((await loaders.loadLeague()).oBarDraws).toHaveLength(meta.ratings.draws);
    expect((await loaders.loadSim()).pi).toHaveLength(5);
    expect((await loaders.loadUnits()).teams).toHaveLength(4);
    expect((await loaders.loadFit()).stats.length).toBeGreaterThan(0);
    const index = await loaders.loadEraIndex();
    expect(index.seasons).toEqual(["1995-96", "2010-11", "2023-24"]);
    for (const season of index.seasons) {
      expect((await loaders.loadEraSeason(season)).season).toBe(season);
    }
    const draws = await loaders.loadDraws(meta);
    expect(draws.offence).toHaveLength(39);
    expect(draws.defence).toHaveLength(39);
  });
});

describe("each guard rejects a broken copy with the right kind", () => {
  it("rejects a missing key in meta", async () => {
    const meta = fixtureRecord("meta.json");
    delete meta.latestSeason;
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "meta.json": JSON.stringify(meta) })).loadMeta(),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("meta.json");
  });

  it("rejects an array whose length disagrees with the draw count", async () => {
    const league = fixtureRecord("league.json");
    const short = Array.isArray(league.oBarDraws) ? league.oBarDraws.slice(0, 19) : [];
    const error = await errorOf(
      createDataLoaders(
        fixtureIo({ "league.json": JSON.stringify({ ...league, oBarDraws: short }) }),
      ).loadLeague(),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("league.json");
  });

  it("rejects a contract version other than the one the site was built for", async () => {
    const meta = fixtureRecord("meta.json");
    const error = await errorOf(
      createDataLoaders(
        fixtureIo({ "meta.json": JSON.stringify({ ...meta, version: CONTRACT_VERSION + 1 }) }),
      ).loadMeta(),
    );
    expect(error.kind).toBe("version");
    expect(error.file).toBe("meta.json");
  });

  it("rejects a non-finite number", async () => {
    const text = fixtureText("league.json");
    const broken = text.replace('"level": 113.5', '"level": 1e999');
    expect(broken).not.toBe(text);
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "league.json": broken })).loadLeague(),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("league.json");
  });

  it("rejects a roster whose minutes do not add to 240", async () => {
    const teams = fixtureRecord("teams.json");
    const list = Array.isArray(teams.teams) ? teams.teams : [];
    const first = list[0];
    if (typeof first !== "object" || first === null || !("roster" in first)) {
      throw new Error("fixture team shape changed");
    }
    const roster = Array.isArray(first.roster) ? first.roster : [];
    const slot = roster[0];
    if (typeof slot !== "object" || slot === null || !("minutes" in slot)) {
      throw new Error("fixture slot shape changed");
    }
    slot.minutes = Number(slot.minutes) + 5;
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "teams.json": JSON.stringify(teams) })).loadTeams(),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("teams.json");
  });

  it("rejects a roster that names a player the data does not have", async () => {
    const text = fixtureText("teams.json");
    const broken = text.replace(/"playerId": 101,/, '"playerId": 9999,');
    expect(broken).not.toBe(text);
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "teams.json": broken })).loadTeams(),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("teams.json");
  });

  it("rejects draws.bin that is one byte short", async () => {
    const loaders = createDataLoaders(fixtureIo());
    const meta = await loaders.loadMeta();
    const bytes = toArrayBuffer(readFileSync(FIXTURE_DIR + "draws.bin"));
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "draws.bin": bytes.slice(0, -1) })).loadDraws(meta),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("draws.bin");
  });
});

describe("draws decode", () => {
  it("reads little-endian Int16 values, negative ones included", async () => {
    const loaders = createDataLoaders(fixtureIo());
    const draws = await loaders.loadDraws(await loaders.loadMeta());
    expect(draws.offence[0]?.[0]).toBeCloseTo(-2.5, 10);
    expect(draws.offence[5]?.[3]).toBeCloseTo(-0.17, 10);
    expect(draws.defence[38]?.[19]).toBeCloseTo(3.18, 10);
    const bytes = toArrayBuffer(readFileSync(FIXTURE_DIR + "draws.bin"));
    const raw = new DataView(bytes).getInt16((38 * 2 * 20 + 19) * 2, true);
    expect(draws.offence[38]?.[19]).toBeCloseTo(raw * 0.01, 10);
  });
});

describe("failures and retries", () => {
  it("reports a missing file with kind missing", async () => {
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "league.json": null })).loadLeague(),
    );
    expect(error.kind).toBe("missing");
    expect(error.file).toBe("league.json");
  });

  it("reports a dropped connection with kind network", async () => {
    const io: DataIo = {
      fetch: (url) =>
        url === "/data/league.json"
          ? Promise.reject(new TypeError("offline"))
          : fixtureIo().fetch(url),
    };
    const error = await errorOf(createDataLoaders(io).loadLeague());
    expect(error.kind).toBe("network");
    expect(error.file).toBe("league.json");
  });

  it("does not cache a failed load, so a retry fetches again and succeeds", async () => {
    const requests: string[] = [];
    let failures = 1;
    const io: DataIo = {
      fetch: (url) => {
        if (url === "/data/league.json" && failures > 0) {
          failures -= 1;
          requests.push("league.json");
          return Promise.reject(new TypeError("offline"));
        }
        return fixtureIo({}, requests).fetch(url);
      },
    };
    const loaders = createDataLoaders(io);
    expect((await errorOf(loaders.loadLeague())).kind).toBe("network");
    const league = await loaders.loadLeague();
    expect(league.season).toBe("2025-26");
    expect(requests.filter((file) => file === "league.json")).toHaveLength(2);
  });
});

describe("shared loads", () => {
  it("fetches a file once when several callers ask at the same time", async () => {
    const requests: string[] = [];
    const loaders = createDataLoaders(fixtureIo({}, requests));
    await Promise.all([loaders.loadMeta(), loaders.loadMeta(), loaders.loadMeta()]);
    expect(requests.filter((file) => file === "meta.json")).toHaveLength(1);
  });

  it("shares one fetch per era season", async () => {
    const requests: string[] = [];
    const loaders = createDataLoaders(fixtureIo({}, requests));
    await Promise.all([
      loaders.loadEraSeason("2010-11"),
      loaders.loadEraSeason("2010-11"),
    ]);
    expect(requests.filter((file) => file === "eras/2010-11.json")).toHaveLength(1);
  });
});
