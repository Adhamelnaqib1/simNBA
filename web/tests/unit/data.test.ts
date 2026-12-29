import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import {
  createDataLoaders,
  DataError,
  type DataIo,
  type DataLoaders,
} from "@/lib/data/load";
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
    expect((await loaders.loadSeasonIndex()).seasons).toEqual(["2025-26", "2012-13"]);
    for (const season of ["2025-26", "2012-13"]) {
      expect((await loaders.loadSeason(season)).season).toBe(season);
    }
    const index = await loaders.loadEraIndex();
    expect(index.seasons).toEqual(["1995-96", "2010-11", "2023-24"]);
    for (const season of index.seasons) {
      expect((await loaders.loadEraSeason(season)).season).toBe(season);
    }
    const draws = await loaders.loadDraws();
    expect(draws.offence).toHaveLength(39);
    expect(draws.defence).toHaveLength(39);
  });
});

describe("the teams a player played for in the latest season", () => {
  /** players.json with one player's teams replaced. */
  function withTeams(id: number, teams: number[]): string {
    return edited("players.json", (r) => {
      const player = arr(r.players).map(obj).find((p) => p.id === id);
      if (!player) throw new Error(`the fixture has no player ${id}`);
      player.teams = teams;
    });
  }

  it("keeps the order of the file, latest last", async () => {
    const text = withTeams(107, [3, 1]);
    const loaders = createDataLoaders(fixtureIo({ "players.json": text }));
    await loaders.loadTeams();
    const { players } = await loaders.loadPlayers();
    expect(players.find((p) => p.id === 107)?.teams).toEqual([3, 1]);
  });

  it("agrees with the rosters in the fixture data, a traded player included", async () => {
    const loaders = createDataLoaders(fixtureIo());
    const { players } = await loaders.loadPlayers();
    const { teams } = await loaders.loadTeams();
    expect(players.find((p) => p.id === 107)?.teams).toEqual([1, 3]);
    for (const player of players) {
      const rosters = teams.filter((t) => t.roster.some((s) => s.playerId === player.id));
      expect([...player.teams].sort()).toEqual(rosters.map((t) => t.id).sort());
    }
  });

  it("allows a team without a roster slot: the minutes there round to 0.0", async () => {
    const loaders = createDataLoaders(fixtureIo({ "players.json": withTeams(112, [4, 2]) }));
    expect((await loaders.loadTeams()).teams).toHaveLength(4);
  });

  it("allows an empty list for a player who did not play", async () => {
    const text = edited("players.json", (r) => {
      const extra = { id: 900, name: "Out All Year", pos: null, lastSeason: "2024-25", teams: [] };
      const empty = { draw: null, o: null, d: null, poss: null, usg: null, shot: null };
      arr(r.players).push({ ...extra, ...empty });
    });
    const loaders = createDataLoaders(fixtureIo({ "players.json": text }));
    await loaders.loadTeams();
    expect((await loaders.loadPlayers()).players.at(-1)?.teams).toEqual([]);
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
    expect(error.message).toBe("meta.json: meta.latestSeason should be present.");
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
    const bytes = toArrayBuffer(readFileSync(FIXTURE_DIR + "draws.bin"));
    const error = await errorOf(
      createDataLoaders(fixtureIo({ "draws.bin": bytes.slice(0, -1) })).loadDraws(),
    );
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe("draws.bin");
  });
});

describe("draws decode", () => {
  it("reads little-endian Int16 values, negative ones included", async () => {
    const loaders = createDataLoaders(fixtureIo());
    const draws = await loaders.loadDraws();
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

  it("reports a server error as a network failure that names the status", async () => {
    const io: DataIo = {
      fetch: (url) =>
        url === "/data/league.json"
          ? Promise.resolve(new Response("oops", { status: 500 }))
          : fixtureIo().fetch(url),
    };
    const error = await errorOf(createDataLoaders(io).loadLeague());
    expect(error.kind).toBe("network");
    expect(error.file).toBe("league.json");
    expect(error.message).toBe("league.json failed to load (status 500).");
  });

  it("reports a body cut off part way through as a network failure", async () => {
    const cut = (): Response =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.error(new Error("connection reset"));
          },
        }),
        { status: 200 },
      );
    const io: DataIo = {
      fetch: (url) =>
        url === "/data/league.json" || url === "/data/draws.bin"
          ? Promise.resolve(cut())
          : fixtureIo().fetch(url),
    };
    const loaders = createDataLoaders(io);
    const league = await errorOf(loaders.loadLeague());
    expect(league.kind).toBe("network");
    expect(league.message).toBe("league.json stopped loading part way through.");
    const draws = await errorOf(loaders.loadDraws());
    expect(draws.kind).toBe("network");
    expect(draws.message).toBe("draws.bin stopped loading part way through.");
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

describe("a single load starts its requests together", () => {
  const loads: [string, string, (l: DataLoaders) => Promise<unknown>][] = [
    ["loadTeams", "teams.json", (l) => l.loadTeams()],
    ["loadUnits", "units.json", (l) => l.loadUnits()],
    ["loadFit", "fit.json", (l) => l.loadFit()],
    ["loadField", "field.json", (l) => l.loadField()],
    ["loadLeague", "league.json", (l) => l.loadLeague()],
    ["loadSim", "sim.json", (l) => l.loadSim()],
    ["loadEraIndex", "eras/index.json", (l) => l.loadEraIndex()],
    ["loadSeasonIndex", "seasons/index.json", (l) => l.loadSeasonIndex()],
  ];

  it.each(loads)("%s asks for its file before meta.json has answered", async (_name, file, load) => {
    const requests: string[] = [];
    let answerMeta: () => void = () => undefined;
    const metaAnswered = new Promise<void>((resolve) => {
      answerMeta = resolve;
    });
    const fixtures = fixtureIo();
    const io: DataIo = {
      fetch: (url) => {
        requests.push(url.slice(BASE.length));
        if (url !== "/data/meta.json") return fixtures.fetch(url);
        return metaAnswered.then(() => fixtures.fetch(url));
      },
    };
    const pending = load(createDataLoaders(io));
    expect(requests).toContain(file);
    answerMeta();
    await pending;
  });
});

describe("a season the era data does not have", () => {
  it("is missing, named as such, and its file is never requested", async () => {
    const requests: string[] = [];
    const loaders = createDataLoaders(fixtureIo({}, requests));
    const error = await errorOf(loaders.loadEraSeason("1990-91"));
    expect(error.kind).toBe("missing");
    expect(error.message).toBe("1990-91 is not in the era data.");
    expect(requests).not.toContain("eras/1990-91.json");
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

type Obj = Record<string, unknown>;

function obj(value: unknown): Obj {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error("fixture shape changed: expected an object");
  }
  return value as Obj;
}

function arr(value: unknown): unknown[] {
  if (!Array.isArray(value)) throw new Error("fixture shape changed: expected a list");
  return value;
}

/** A fresh copy of a fixture file with one edit applied, as the text a server would send. */
function edited(file: string, edit: (root: Obj) => void): string {
  const root = fixtureRecord(file);
  edit(root);
  return JSON.stringify(root);
}

interface GuardCase {
  name: string;
  file: string;
  override: Override;
  load: (loaders: DataLoaders) => Promise<unknown>;
  /** The exact sentence the failure must show, when the rule's wording is part of the contract. */
  message?: string;
}

const guardCases: GuardCase[] = [
  // eras/index.json: model variance, environment, era distance, drift
  {
    name: "a negative model constant",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(obj(r.models).pts).variance).const = -0.1;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "a negative distance term in a model",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(obj(r.models).pts).variance).distance = -0.5;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "a negative inverse-minutes term in a model",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(obj(r.models).pts).variance).invMinutes = -0.01;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "a negative point-squared term in a model",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(obj(r.models).pts).variance).pointSq = -0.05;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "a model whose variance terms are all zero",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(r.models).pts).variance = { const: 0, distance: 0, invMinutes: 0, pointSq: 0 };
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.variance should be at least one term above zero.",
  },
  {
    name: "a model with a zero spread of the environment",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(r.models).pts).envSd = [4, 0, 0.03, 0.1];
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.envSd[1] should be above zero.",
  },
  {
    name: "a model with a zero spread of the league means",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(r.models).pts).meanSd = 0;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.meanSd should be above zero.",
  },
  {
    name: "model quantiles equal (not above each other)",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(r.models).pts).qLo = 1.9;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.qHi should be above qLo.",
  },
  {
    name: "a model shift that is missing",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(obj(r.models).pts).shift = null;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.shift should be a finite number.",
  },
  {
    name: "a model environment coefficient that is missing",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(obj(r.models).pts).env)[1] = null;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.env[1] should be a finite number.",
  },
  {
    name: "a model environment-relative coefficient that is missing",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(obj(r.models).pts).envRel)[2] = null;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.envRel[2] should be a finite number.",
  },
  {
    name: "a zero league mean in one season",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(r.means).pts)[1] = 0;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.means.pts[1] should be above zero.",
  },
  {
    name: "a league mean list one season short",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(r.means).pts).pop();
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.means.pts should be a list of 3 items, found 2.",
  },
  {
    name: "an environment row with one value too few",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(arr(r.env)[0]).pop();
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.env[0] should be a list of 4 items, found 3.",
  },
  {
    name: "an environment list one season short",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      r.env = arr(r.env).slice(0, -1);
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.env should be a list of 3 items, found 2.",
  },
  {
    name: "an environment value that is missing",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(arr(r.env)[1])[2] = null;
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.env[1][2] should be a finite number.",
  },
  {
    name: "a negative era distance (symmetric, so the matrix check passes)",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      const three = obj(r.three);
      const d = arr(three.distance).map((row) => arr(row));
      arr(d[0])[1] = -0.31;
      arr(d[1])[0] = -0.31;
      three.distance = d;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "eras that leave a season out",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      r.eras = [
        { id: 0, first: "1995-96", last: "1995-96", label: "Fixture early" },
        { id: 1, first: "2023-24", last: "2023-24", label: "Fixture late" },
      ];
    }),
    load: (l) => l.loadEraIndex(),
    message:
      "eras/index.json: eras.eras[1].first should be the season right after the previous era's last.",
  },
  {
    name: "eras that stop before the last season",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      r.eras = [{ id: 0, first: "1995-96", last: "2010-11", label: "Fixture early" }];
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.eras should be a list covering every season in order.",
  },
  {
    name: "an era whose last season comes before its first",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(arr(r.eras)[0]).last = "1994-95";
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.eras[0].last should be the same season as first or later.",
  },
  {
    name: "a negative drift in the three-point trend",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(r.three).drift = -0.02;
    }),
    load: (l) => l.loadEraIndex(),
  },
  // eras/<season>.json: minutes, totals, ids
  {
    name: "zero minutes on a recorded total",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.minutes).pts)[0] = 0;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "negative minutes on a recorded total",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.minutes).pts)[0] = -5;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "a total with no minutes beside it",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.minutes).pts)[0] = null;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "minutes with no total beside them",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.total).pts)[0] = null;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "a negative total",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.total).pts)[0] = -3;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "a duplicate era id",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(r.ids)[1] = arr(r.ids)[0];
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "a fractional era id",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(r.ids)[0] = 1001.5;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  // seasons/index.json and seasons/<season>.json
  {
    name: "the same season twice in the index",
    file: "seasons/index.json",
    override: edited("seasons/index.json", (r) => {
      r.seasons = ["2025-26", "2025-26"];
    }),
    load: (l) => l.loadSeasonIndex(),
  },
  {
    name: "the seasons in oldest-first order",
    file: "seasons/index.json",
    override: edited("seasons/index.json", (r) => {
      r.seasons = ["2012-13", "2025-26"];
    }),
    load: (l) => l.loadSeasonIndex(),
  },
  {
    name: "held cases above the number of cases",
    file: "seasons/index.json",
    override: edited("seasons/index.json", (r) => {
      obj(r.test).held = 61;
      obj(r.test).n = 60;
    }),
    load: (l) => l.loadSeasonIndex(),
  },
  {
    name: "a season file with no teams",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      r.teams = [];
      r.games = [];
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a zero sigma in the season model",
    file: "seasons/index.json",
    override: edited("seasons/index.json", (r) => {
      obj(r.model).sigma = 0;
    }),
    load: (l) => l.loadSeasonIndex(),
  },
  {
    name: "a season file for another season",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      r.season = "2025-26";
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a game between positions outside the teams",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      arr(arr(r.games)[0])[1] = 4;
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a team that plays itself",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      arr(r.games)[0] = [1, 1];
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a duplicate team id in a season",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      obj(arr(r.teams)[1]).id = obj(arr(r.teams)[0]).id;
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a roster in a season that does not total 240 minutes",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      const slot = obj(arr(obj(arr(r.teams)[0]).roster)[0]);
      slot.minutes = Number(slot.minutes) + 5;
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a player listed twice in one season roster",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      const roster = arr(obj(arr(r.teams)[0]).roster);
      obj(roster[1]).playerId = obj(roster[0]).playerId;
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a player in a season roster who is not in players.json",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      obj(arr(obj(arr(r.teams)[0]).roster)[0]).playerId = 999999;
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a conference that is neither East nor West",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      obj(arr(r.teams)[0]).conf = "North";
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a game with a negative team position",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      arr(r.games)[0] = [-1, 0];
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a player at 60 minutes in a season, with the team still at 240",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      const roster = arr(obj(arr(r.teams)[0]).roster);
      const first = obj(roster[0]);
      const second = obj(roster[1]);
      const extra = 60 - Number(first.minutes);
      first.minutes = 60;
      second.minutes = Number(second.minutes) - extra;
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a record with negative losses",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      obj(arr(r.teams)[0]).record = { w: 7, l: -1 };
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  {
    name: "a negative record in a season",
    file: "seasons/2012-13.json",
    override: edited("seasons/2012-13.json", (r) => {
      obj(arr(r.teams)[0]).record = { w: -1, l: 7 };
    }),
    load: (l) => l.loadSeason("2012-13"),
  },
  // teams.json asOf
  {
    name: "teams.json without the date its rosters were read",
    file: "teams.json",
    override: edited("teams.json", (r) => {
      delete r.asOf;
    }),
    load: (l) => l.loadTeams(),
  },
  {
    name: "a teams.json date that is not YYYY-MM-DD",
    file: "teams.json",
    override: edited("teams.json", (r) => {
      r.asOf = "2025/10/20";
    }),
    load: (l) => l.loadTeams(),
  },
  // players.json and teams.json
  {
    name: "a duplicate player id",
    file: "players.json",
    override: edited("players.json", (r) => {
      arr(r.players)[1] = { ...obj(arr(r.players)[1]), id: 101 };
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a fractional player id",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).id = 101.5;
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a fractional team id",
    file: "teams.json",
    override: edited("teams.json", (r) => {
      obj(arr(r.teams)[0]).id = 1.5;
    }),
    load: (l) => l.loadTeams(),
  },
  // players.json: the teams of the latest season, checked with teams.json where they need it
  {
    name: "a player without a team list",
    file: "players.json",
    override: edited("players.json", (r) => {
      delete obj(arr(r.players)[0]).teams;
    }),
    load: (l) => l.loadPlayers(),
    message: "players.json: players[0].teams should be present.",
  },
  {
    name: "a player team that is not a whole number",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).teams = ["1"];
    }),
    load: (l) => l.loadPlayers(),
    message: "players.json: players[0].teams[0] should be a whole number.",
  },
  {
    name: "a player with one team twice",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).teams = [1, 1];
    }),
    load: (l) => l.loadPlayers(),
    message: "players.json: players[0].teams should be unique.",
  },
  {
    name: "a player team that is not in teams.json",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).teams = [99, 1];
    }),
    load: (l) => l.loadTeams(),
    message: "players.json: player 101 teams should be teams in teams.json (found 99).",
  },
  {
    name: "a roster player whose team list leaves the team out",
    file: "teams.json",
    override: edited("teams.json", (r) => {
      // Player 112 plays for team 2 only; the edit puts the player in a slot of team 1.
      obj(arr(obj(arr(r.teams)[0]).roster)[0]).playerId = 112;
    }),
    load: (l) => l.loadTeams(),
    message:
      "teams.json: teams.teams[0].roster[0].playerId should be a player who lists team 1 in players.json.",
  },
  // eras/players.json
  {
    name: "a duplicate era player id",
    file: "eras/players.json",
    override: edited("eras/players.json", (r) => {
      obj(arr(r.players)[1]).id = 1001;
    }),
    load: (l) => l.loadEraPlayers(),
  },
  {
    name: "a fractional era player id",
    file: "eras/players.json",
    override: edited("eras/players.json", (r) => {
      obj(arr(r.players)[0]).id = 1001.25;
    }),
    load: (l) => l.loadEraPlayers(),
  },
  {
    name: "an era player season index past the last season",
    file: "eras/players.json",
    override: edited("eras/players.json", (r) => {
      obj(arr(r.players)[0]).seasons = [0, 3];
    }),
    load: (l) => l.loadEraPlayers(),
  },
  {
    name: "era player season indexes out of order",
    file: "eras/players.json",
    override: edited("eras/players.json", (r) => {
      obj(arr(r.players)[0]).seasons = [2, 1];
    }),
    load: (l) => l.loadEraPlayers(),
  },
  // units.json
  {
    name: "a units table with no fives",
    file: "units.json",
    override: edited("units.json", (r) => {
      const table = obj(obj(arr(r.teams)[0]).o);
      table.fives = [];
      table.weights = [];
    }),
    load: (l) => l.loadUnits(),
    message: "units.json: units.teams[0].o.fives should be at least one five.",
  },
  {
    name: "a units table with no positive weight",
    file: "units.json",
    override: edited("units.json", (r) => {
      obj(obj(arr(r.teams)[0]).o).weights = arr(obj(obj(arr(r.teams)[0]).o).weights).map(() => 0);
    }),
    load: (l) => l.loadUnits(),
  },
  {
    name: "a negative units weight",
    file: "units.json",
    override: edited("units.json", (r) => {
      arr(obj(obj(arr(r.teams)[0]).d).weights)[0] = -1;
    }),
    load: (l) => l.loadUnits(),
  },
  {
    name: "a units table for an unknown team",
    file: "units.json",
    override: edited("units.json", (r) => {
      obj(arr(r.teams)[0]).teamId = 99;
    }),
    load: (l) => l.loadUnits(),
  },
  // fit.json
  {
    name: "a fit that names an unknown player",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.players)[0]).playerId = 9999;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit that names a player twice",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.players)[1]).playerId = obj(arr(r.players)[0]).playerId;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit that names an unknown team",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.players)[0]).teamId = 99;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit team entry for an unknown team",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.teams)[0]).teamId = 99;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit with no draws",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.stats)[0]).draws = [];
    }),
    load: (l) => l.loadFit(),
  },
  // meta.json
  {
    name: "two accuracy tests with the same key",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(arr(r.tests)[1]).key = obj(arr(r.tests)[0]).key;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a coverage share above one",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.coverage).net).coverage = 1.2;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a nominal coverage below zero",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.coverage).ortg).nominal = -0.95;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a simulator usage share above one",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      r.simulatorUsageMissing = 1.5;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a player usage share above one",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).usg = 1.5;
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a rated player's fields mixed with an unrated player's",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[39]).o = 0.5;
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a position outside the seven known",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).pos = "Z";
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a draw column past the last draw column",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).draw = 39;
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "one rated player fewer than the draw columns",
    file: "players.json",
    override: edited("players.json", (r) => {
      const player = obj(arr(r.players)[0]);
      player.draw = null;
      player.o = null;
      player.d = null;
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a draw column used by two players",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[1]).draw = 0;
    }),
    load: (l) => l.loadPlayers(),
  },
  {
    name: "a roster slot above 48 minutes (the team still adds to 240)",
    file: "teams.json",
    override: edited("teams.json", (r) => {
      const roster = arr(obj(arr(r.teams)[0]).roster);
      const first = obj(roster[0]);
      const second = obj(roster[1]);
      const extra = 49 - Number(first.minutes);
      first.minutes = 49;
      second.minutes = Number(second.minutes) - extra;
    }),
    load: (l) => l.loadTeams(),
  },
  {
    name: "simulator probabilities adding to more than one",
    file: "sim.json",
    override: edited("sim.json", (r) => {
      arr(r.pi)[0] = 0.35;
    }),
    load: (l) => l.loadSim(),
  },
  {
    name: "usage spline knots out of order",
    file: "league.json",
    override: edited("league.json", (r) => {
      arr(obj(r.usage).knots)[2] = -0.7;
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "usage spline with one coefficient too few",
    file: "league.json",
    override: edited("league.json", (r) => {
      arr(obj(r.usage).coef).pop();
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "a defence league mean list one draw short",
    file: "league.json",
    override: edited("league.json", (r) => {
      r.dBarDraws = arr(r.dBarDraws).slice(0, -1);
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "an offence league mean list one draw long",
    file: "league.json",
    override: edited("league.json", (r) => {
      r.oBarDraws = [...arr(r.oBarDraws), 1.1];
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "a five with a position past the last player",
    file: "units.json",
    override: edited("units.json", (r) => {
      arr(arr(obj(obj(arr(r.teams)[0]).o).fives)[0])[0] = 99;
    }),
    load: (l) => l.loadUnits(),
  },
  {
    name: "a five with the same player twice",
    file: "units.json",
    override: edited("units.json", (r) => {
      const five = arr(arr(obj(obj(arr(r.teams)[0]).o).fives)[0]);
      five[1] = five[0];
    }),
    load: (l) => l.loadUnits(),
  },
  {
    name: "an era distance matrix not symmetric",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(arr(obj(r.three).distance)[0])[1] = 0.33;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "a three-point interval above one",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      obj(arr(r.three)[0]).hi = 1.2;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "an era season with one name too few",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      r.names = arr(r.names).slice(0, -1);
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.names should be a list of 40 items, found 39.",
  },
  {
    name: "an era file for a different season than its name",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      r.season = "2011-12";
    }),
    load: (l) => l.loadEraSeason("2010-11"),
  },
  {
    name: "an era season with no games column",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      delete r.games;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.games should be present.",
  },
  {
    name: "an era season with one game count too few",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      r.games = arr(r.games).slice(0, -1);
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.games should be a list of 40 items, found 39.",
  },
  {
    name: "an era season with a game count of zero",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(r.games)[0] = 0;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.games[0] should be a whole number above zero.",
  },
  {
    name: "an era season with a fractional game count",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(r.games)[0] = 2.5;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.games[0] should be a whole number.",
  },
  {
    name: "an era season with no game minutes column",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      delete r.gameMinutes;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.gameMinutes should be present.",
  },
  {
    name: "an era season with one game minutes figure too few",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      r.gameMinutes = arr(r.gameMinutes).slice(0, -1);
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.gameMinutes should be a list of 40 items, found 39.",
  },
  {
    name: "an era season with zero season minutes for a player",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(r.gameMinutes)[0] = 0;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.gameMinutes[0] should be above zero.",
  },
  {
    name: "a fit player whose roles add to more than one",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      const roles = arr(obj(arr(r.players)[0]).roles);
      roles[0] = Number(roles[0]) + 0.5;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit term with a role index past the last role",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(obj(arr(r.stats)[0]).terms)[0]).role = 3;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "rating draws not equal to the draws file",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.ratings).draws = 21;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "an accuracy test on a page that does not exist",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(arr(r.tests)[0]).pages = ["nowhere"];
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a negative miss spread for net in the team range",
    file: "league.json",
    override: edited("league.json", (r) => {
      obj(r.missSd).net = -1;
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "no miss spread for the before-and-after change",
    file: "league.json",
    override: edited("league.json", (r) => {
      delete r.changeMissSd;
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "a before-and-after miss spread that is not a number",
    file: "league.json",
    override: edited("league.json", (r) => {
      obj(r.changeMissSd).ortg = "0.7";
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "net coverage without the learned miss above one",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.coverage).netBefore).coverage = 1.2;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "no coverage for the before-and-after change",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      delete obj(r.coverage).change;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a provenance block with no training tiers (the list is empty)",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.provenance).projection).tiers = [];
    }),
    load: (l) => l.loadMeta(),
    message: "meta.json: meta.provenance.projection.tiers should be at least one tier.",
  },
  {
    name: "a negative probability with the rest adding to one",
    file: "sim.json",
    override: edited("sim.json", (r) => {
      r.pi = [-0.1, 0.6, 0.3, 0.1, 0.1];
    }),
    load: (l) => l.loadSim(),
  },
  {
    name: "a spline usage curve with fewer than three knots",
    file: "league.json",
    override: edited("league.json", (r) => {
      obj(r.usage).knots = [-1, 1];
      obj(r.usage).coef = [0.1];
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "a linear usage curve that lists knots",
    file: "league.json",
    override: edited("league.json", (r) => {
      obj(r.usage).basis = "linear";
      obj(r.usage).knots = [-1, 0, 1, 2];
      obj(r.usage).coef = [0.1];
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "a linear usage curve with two coefficients",
    file: "league.json",
    override: edited("league.json", (r) => {
      obj(r.usage).basis = "linear";
      obj(r.usage).knots = [];
      obj(r.usage).coef = [0.1, 0.2];
    }),
    load: (l) => l.loadLeague(),
  },
  {
    name: "a units table naming a player the data does not have",
    file: "units.json",
    override: edited("units.json", (r) => {
      arr(obj(arr(r.teams)[0]).players)[0] = 9999;
    }),
    load: (l) => l.loadUnits(),
  },
  {
    name: "a non-zero era distance on the diagonal",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(arr(obj(r.three).distance)[1])[1] = 0.1;
    }),
    load: (l) => l.loadEraIndex(),
  },
  {
    name: "an era distance list with no seasons",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      r.seasons = [];
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.seasons should be at least one season.",
  },
  {
    name: "a fit player with a negative role share",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.players)[0]).roles = [-0.2, 0.6, 0.6];
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit term with an axis past the last axis",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(obj(arr(r.stats)[0]).terms)[0]).axis = 2;
    }),
    load: (l) => l.loadFit(),
  },
  {
    name: "a fit with no roles",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      r.roles = [];
    }),
    load: (l) => l.loadFit(),
    message: "fit.json: fit.roles should be at least one role.",
  },
  {
    name: "an era season whose minutes name different stats from its totals",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      delete obj(r.minutes).pts;
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.minutes should be the same stats as era.total.",
  },
  {
    name: "a style test marked as used",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.styleTest).used = true;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a draw count of zero",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.drawsFile).draws = 0;
      obj(r.ratings).draws = 0;
    }),
    load: (l) => l.loadMeta(),
    message: "meta.json: meta.drawsFile.draws should be a whole number above zero.",
  },
  {
    name: "a player name that is not text",
    file: "players.json",
    override: edited("players.json", (r) => {
      obj(arr(r.players)[0]).name = 7;
    }),
    load: (l) => l.loadPlayers(),
    message: "players.json: players[0].name should be text.",
  },
  {
    name: "a yes-or-no flag that is not true or false",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.ratings).includesHeldout = "yes";
    }),
    load: (l) => l.loadMeta(),
    message: "meta.json: meta.ratings.includesHeldout should be true or false.",
  },
  {
    name: "a list that is an object",
    file: "players.json",
    override: edited("players.json", (r) => {
      r.players = {};
    }),
    load: (l) => l.loadPlayers(),
    message: "players.json: players.players should be a list.",
  },
  {
    name: "a root that is null",
    file: "meta.json",
    override: "null",
    load: (l) => l.loadMeta(),
    message: "meta.json: meta should be an object.",
  },
  {
    name: "a file that is not JSON",
    file: "league.json",
    override: "{",
    load: (l) => l.loadLeague(),
    message: "league.json is not valid JSON.",
  },
  {
    name: "an era player in no season",
    file: "eras/players.json",
    override: edited("eras/players.json", (r) => {
      obj(arr(r.players)[0]).seasons = [];
    }),
    load: (l) => l.loadEraPlayers(),
  },
  {
    name: "a shrink factor of zero (inside its interval, so only the above-zero rule fails)",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.shrink).factor = 0;
      obj(r.shrink).lo = 0;
    }),
    load: (l) => l.loadMeta(),
    message: "meta.json: meta.shrink.factor should be above zero.",
  },
  {
    name: "a shrink factor below its interval",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.shrink).factor = 0.5;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a shrink factor above its interval",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.shrink).factor = 1.0;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a shrink count of zero",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.shrink).n = 0;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a shrink count that is not whole",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(r.shrink).n = 480.5;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a held-out count of zero",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.shrink).heldout).n = 0;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a held-out error of zero before shrinking",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.shrink).heldout).before = 0;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a held-out error below zero after shrinking",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.shrink).heldout).after = -1;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a with-season change coverage above one",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.coverage).changeWithSeason).coverage = 1.2;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "no coverage for the change with a season's drift",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      delete obj(r.coverage).changeWithSeason;
    }),
    load: (l) => l.loadMeta(),
  },
  {
    name: "a training span with one season",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(obj(r.provenance).projection).trainSeasons = ["2007-08"];
    }),
    load: (l) => l.loadMeta(),
    message: "meta.json: meta.provenance.projection.trainSeasons should be a list of 2 items, found 1.",
  },
  {
    name: "a simulator table with four probabilities",
    file: "sim.json",
    override: edited("sim.json", (r) => {
      r.pi = [0.25, 0.45, 0.25, 0.05];
    }),
    load: (l) => l.loadSim(),
    message: "sim.json: sim.pi should be a list of 5 items, found 4.",
  },
  {
    name: "a unit five with four players",
    file: "units.json",
    override: edited("units.json", (r) => {
      arr(arr(obj(obj(arr(r.teams)[0]).o).fives)[0]).pop();
    }),
    load: (l) => l.loadUnits(),
    message: "units.json: units.teams[0].o.fives[0] should be a list of 5 items, found 4.",
  },
  {
    name: "unit weights one short of the fives",
    file: "units.json",
    override: edited("units.json", (r) => {
      arr(obj(obj(arr(r.teams)[0]).o).weights).pop();
    }),
    load: (l) => l.loadUnits(),
    message: "units.json: units.teams[0].o.weights should be a list of 6 items, found 5.",
  },
  {
    name: "an era distance matrix with one row too few",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      obj(r.three).distance = arr(obj(r.three).distance).slice(0, -1);
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.three.distance should be a list of 3 items, found 2.",
  },
  {
    name: "an era distance row one short",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(arr(obj(r.three).distance)[1]).pop();
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.three.distance[1] should be a list of 3 items, found 2.",
  },
  {
    name: "a model list of env coefficients one term short",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(obj(r.models).pts).env).pop();
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.models.pts.env should be a list of 4 items, found 3.",
  },
  {
    name: "an actual-maximum list one season short",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(r.actualMax).pts).pop();
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.actualMax.pts should be a list of 3 items, found 2.",
  },
  {
    name: "a three-point intercept list one season short",
    file: "eras/index.json",
    override: edited("eras/index.json", (r) => {
      arr(obj(r.three).intercept).pop();
    }),
    load: (l) => l.loadEraIndex(),
    message: "eras/index.json: eras.three.intercept should be a list of 3 items, found 2.",
  },
  {
    name: "a season's totals one player short",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.total).pts).pop();
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.total.pts should be a list of 40 items, found 39.",
  },
  {
    name: "a season's minutes one player short",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      arr(obj(r.minutes).pts).pop();
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.minutes.pts should be a list of 40 items, found 39.",
  },
  {
    name: "a season's three-point list one player short",
    file: "eras/2010-11.json",
    override: edited("eras/2010-11.json", (r) => {
      r.three = arr(r.three).slice(0, -1);
    }),
    load: (l) => l.loadEraSeason("2010-11"),
    message: "eras/2010-11.json: era.three should be a list of 40 items, found 39.",
  },
  {
    name: "a fit team with one offence value for two axes",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      arr(obj(arr(r.teams)[0]).o).pop();
    }),
    load: (l) => l.loadFit(),
    message: "fit.json: fit.teams[0].o should be a list of 2 items, found 1.",
  },
  {
    name: "a fit team with one defence value for two axes",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      arr(obj(arr(r.teams)[0]).d).pop();
    }),
    load: (l) => l.loadFit(),
    message: "fit.json: fit.teams[0].d should be a list of 2 items, found 1.",
  },
  {
    name: "a fit player with two role shares for three roles",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      obj(arr(r.players)[0]).roles = [0.6, 0.4];
    }),
    load: (l) => l.loadFit(),
    message: "fit.json: fit.players[0].roles should be a list of 3 items, found 2.",
  },
  {
    name: "a fit statistic with two betas for three terms",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      arr(obj(arr(r.stats)[0]).beta).pop();
    }),
    load: (l) => l.loadFit(),
    message: "fit.json: fit.stats[0].beta should be a list of 3 items, found 2.",
  },
  {
    name: "a fit draw with two values for three terms",
    file: "fit.json",
    override: edited("fit.json", (r) => {
      arr(arr(obj(arr(r.stats)[0]).draws)[0]).pop();
    }),
    load: (l) => l.loadFit(),
    message: "fit.json: fit.stats[0].draws[0] should be a list of 3 items, found 2.",
  },
  {
    name: "an accuracy test on a stat that does not exist",
    file: "meta.json",
    override: edited("meta.json", (r) => {
      obj(arr(r.tests)[2]).stat = "fg9";
    }),
    load: (l) => l.loadMeta(),
  },
];

describe("a test shown only on the testing page", () => {
  it("loads with an empty pages list and keeps its place in the tests", async () => {
    const meta = await createDataLoaders(
      fixtureIo({
        "meta.json": edited("meta.json", (r) => {
          obj(arr(r.tests)[0]).pages = [];
        }),
      }),
    ).loadMeta();
    expect(meta.tests[0]?.pages).toEqual([]);
    expect(meta.tests.length).toBe(arr(fixtureRecord("meta.json").tests).length);
  });

  it("still refuses a page name the site does not know", async () => {
    const loaders = createDataLoaders(
      fixtureIo({
        "meta.json": edited("meta.json", (r) => {
          obj(arr(r.tests)[0]).pages = ["nowhere"];
        }),
      }),
    );
    const error = await errorOf(loaders.loadMeta());
    expect(error.kind).toBe("invalid");
  });
});

describe("the system fit's data tiers", () => {
  it("loads the player tracking and play types tiers the export names", async () => {
    const meta = await createDataLoaders(
      fixtureIo({
        "meta.json": edited("meta.json", (r) => {
          obj(obj(obj(r.provenance).fit)).tiers = ["box", "shot zones", "tracking", "play types"];
        }),
      }),
    ).loadMeta();
    expect(meta.provenance.fit.tiers).toEqual(["box", "shot zones", "tracking", "play types"]);
  });

  it("still refuses a tier name the site does not know", async () => {
    const loaders = createDataLoaders(
      fixtureIo({
        "meta.json": edited("meta.json", (r) => {
          obj(obj(obj(r.provenance).fit)).tiers = ["box", "tracking-v2"];
        }),
      }),
    );
    const error = await errorOf(loaders.loadMeta());
    expect(error.kind).toBe("invalid");
  });
});

describe("every guard rule rejects its broken copy as invalid", () => {
  it.each(guardCases)("rejects $name", async ({ file, override, load, message }) => {
    const loaders = createDataLoaders(fixtureIo({ [file]: override }));
    const error = await errorOf(load(loaders));
    expect(error.kind).toBe("invalid");
    expect(error.file).toBe(file);
    if (message !== undefined) expect(error.message).toBe(message);
  });
});

describe("every loader waits for a valid meta first", () => {
  const loaders: [string, (l: DataLoaders) => Promise<unknown>][] = [
    ["loadPlayers", (l) => l.loadPlayers()],
    ["loadTeams", (l) => l.loadTeams()],
    ["loadField", (l) => l.loadField()],
    ["loadLeague", (l) => l.loadLeague()],
    ["loadSim", (l) => l.loadSim()],
    ["loadUnits", (l) => l.loadUnits()],
    ["loadEraIndex", (l) => l.loadEraIndex()],
    ["loadEraSeason", (l) => l.loadEraSeason("2010-11")],
    ["loadEraPlayers", (l) => l.loadEraPlayers()],
    ["loadSeasonIndex", (l) => l.loadSeasonIndex()],
    ["loadSeason", (l) => l.loadSeason("2012-13")],
    ["loadFit", (l) => l.loadFit()],
    ["loadDraws", (l) => l.loadDraws()],
  ];
  const version2 = edited("meta.json", (r) => {
    r.version = CONTRACT_VERSION + 1;
  });

  it.each(loaders)("%s rejects a version other than the site's", async (_name, load) => {
    const error = await errorOf(load(createDataLoaders(fixtureIo({ "meta.json": version2 }))));
    expect(error.kind).toBe("version");
    expect(error.file).toBe("meta.json");
  });

  it.each([
    ["loadField", (l: DataLoaders) => l.loadField(), "field.json"],
    ["loadLeague", (l: DataLoaders) => l.loadLeague(), "league.json"],
    ["loadSim", (l: DataLoaders) => l.loadSim(), "sim.json"],
    ["loadEraIndex", (l: DataLoaders) => l.loadEraIndex(), "eras/index.json"],
  ])("%s reports the version, not a missing file, when meta has another version", async (_name, load, file) => {
    const io = fixtureIo({ "meta.json": version2, [file]: null });
    const error = await errorOf(load(createDataLoaders(io)));
    expect(error.kind).toBe("version");
    expect(error.file).toBe("meta.json");
  });

  it("reports the version, not a missing teams.json, when meta has another version", async () => {
    const io = fixtureIo({ "meta.json": version2, "teams.json": null });
    const error = await errorOf(createDataLoaders(io).loadTeams());
    expect(error.kind).toBe("version");
    expect(error.file).toBe("meta.json");
  });
});

describe("the season files", () => {
  it("has no season the index does not list: missing, and its file is never requested", async () => {
    const requests: string[] = [];
    const loaders = createDataLoaders(fixtureIo({}, requests));
    const error = await errorOf(loaders.loadSeason("1990-91"));
    expect(error.kind).toBe("missing");
    expect(error.message).toBe("1990-91 is not in the season data.");
    expect(requests).not.toContain("seasons/1990-91.json");
  });

  it("shares one fetch of the index and one fetch per season", async () => {
    const requests: string[] = [];
    const loaders = createDataLoaders(fixtureIo({}, requests));
    await Promise.all([
      loaders.loadSeasonIndex(),
      loaders.loadSeasonIndex(),
      loaders.loadSeason("2012-13"),
      loaders.loadSeason("2012-13"),
    ]);
    expect(requests.filter((file) => file === "seasons/index.json")).toHaveLength(1);
    expect(requests.filter((file) => file === "seasons/2012-13.json")).toHaveLength(1);
  });

  it("retries a season file whose first load failed", async () => {
    const base = fixtureIo();
    let failed = false;
    const io: DataIo = {
      fetch: (url) => {
        if (url === "/data/seasons/2012-13.json" && !failed) {
          failed = true;
          return Promise.reject(new TypeError("Failed to fetch"));
        }
        return base.fetch(url);
      },
    };
    const loaders = createDataLoaders(io);
    const error = await errorOf(loaders.loadSeason("2012-13"));
    expect(error.kind).toBe("network");
    expect(error.file).toBe("seasons/2012-13.json");
    expect((await loaders.loadSeason("2012-13")).season).toBe("2012-13");
  });

  it("keeps a player's team in a past season apart from players.json, which is about the newest season", async () => {
    const loaders = createDataLoaders(fixtureIo());
    const past = await loaders.loadSeason("2012-13");
    const pastTeams = past.teams.filter((t) => t.roster.some((s) => s.playerId === 107));
    expect(pastTeams.map((t) => t.id)).toEqual([2]);
    const newest = await loaders.loadSeason("2025-26");
    const newestTeams = newest.teams.filter((t) => t.roster.some((s) => s.playerId === 107));
    expect(newestTeams.map((t) => t.id)).toEqual([1, 3]);
    const { players } = await loaders.loadPlayers();
    expect(players.find((p) => p.id === 107)?.teams).toEqual([1, 3]);
  });

  it("keeps a team's record null while its season is not over", async () => {
    const text = edited("seasons/2012-13.json", (r) => {
      obj(arr(r.teams)[0]).record = null;
    });
    const loaders = createDataLoaders(fixtureIo({ "seasons/2012-13.json": text }));
    const season = await loaders.loadSeason("2012-13");
    expect(season.teams[0]?.record).toBeNull();
    expect(season.teams[1]?.record).toEqual({ w: 3, l: 3 });
  });

  it("reads the date of the rosters from teams.json", async () => {
    const loaders = createDataLoaders(fixtureIo());
    expect((await loaders.loadTeams()).asOf).toBe("2025-10-20");
  });
});
