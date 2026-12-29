/**
 * Loads the files Python exports into `/data/`. Every file is fetched once and shared; a failed
 * load is not kept, so the next call fetches again. Each file is checked by hand against the
 * contract in `types.ts` before any caller sees it. Nothing here uses `any` or a blind cast.
 */
import { MAX_MINUTES, TEAM_MINUTES } from "./limits";
import {
  CONTRACT_VERSION,
  ERA_STATS,
  type Conference,
  type Coverage,
  ERA_ENV,
  type EraIndex,
  type EraModel,
  type EraPlayersFile,
  type EraSeason,
  type EraStat,
  type FieldFile,
  type FieldPoint,
  type FitFile,
  type FitStat,
  type League,
  type Meta,
  type Player,
  type PlayersFile,
  type Position,
  type Provenance,
  type SeasonFile,
  type SeasonIndex,
  type SeasonTeam,
  type SimFile,
  type Slot,
  type Team,
  type TeamsFile,
  type TestResult,
  type Tier,
  type ToolPage,
  type UnitTable,
  type UnitsFile,
  type UsageCurve,
  type Verdict,
} from "./types";

export const DATA_BASE = "/data/";

export { MAX_MINUTES, TEAM_MINUTES };
const MINUTES_TOLERANCE = 0.01;
const PI_TOLERANCE = 1e-9;

export type DataErrorKind = "network" | "missing" | "invalid" | "version";

/** A failed load. `file` is the data file name; `message` is one plain sentence. */
export class DataError extends Error {
  readonly kind: DataErrorKind;
  readonly file: string;

  constructor(kind: DataErrorKind, file: string, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "DataError";
    this.kind = kind;
    this.file = file;
  }
}

/** The only thing the loaders need from the outside world: a way to fetch a URL. */
export interface DataIo {
  fetch(url: string): Promise<Response>;
}

export const browserIo: DataIo = { fetch: (url) => fetch(url) };

/** draws.bin, decoded. `offence[k][b]` is player column k in draw b, already times the scale. */
export interface Draws {
  readonly draws: number;
  readonly offence: readonly Float64Array[];
  readonly defence: readonly Float64Array[];
}

export interface DataLoaders {
  loadMeta(): Promise<Meta>;
  loadPlayers(): Promise<PlayersFile>;
  loadTeams(): Promise<TeamsFile>;
  loadField(): Promise<FieldFile>;
  loadLeague(): Promise<League>;
  loadSim(): Promise<SimFile>;
  loadUnits(): Promise<UnitsFile>;
  loadEraIndex(): Promise<EraIndex>;
  loadEraSeason(season: string): Promise<EraSeason>;
  loadEraPlayers(): Promise<EraPlayersFile>;
  loadFit(): Promise<FitFile>;
  loadDraws(): Promise<Draws>;
  loadSeasonIndex(): Promise<SeasonIndex>;
  loadSeason(season: string): Promise<SeasonFile>;
}

interface Cell<T> {
  promise?: Promise<T>;
}

function cell<T>(): Cell<T> {
  return {};
}

/** Shares one in-flight or finished load. A rejected load clears itself so the next call retries. */
function memo<T>(slot: Cell<T>, load: () => Promise<T>): Promise<T> {
  const existing = slot.promise;
  if (existing) return existing;
  const fresh = load();
  slot.promise = fresh;
  fresh.catch(() => {
    if (slot.promise === fresh) slot.promise = undefined;
  });
  return fresh;
}

/**
 * Passes one file's load on once the meta check has passed. The caller starts both together, so
 * the requests do not wait for each other, and a failed meta check is the error reported whatever
 * else failed. The file gets a handler here so an early failure is never an unhandled rejection;
 * it is still returned, so its own error still reaches the caller.
 */
async function behindMeta<T>(meta: Promise<Meta>, file: Promise<T>): Promise<T> {
  file.catch(() => undefined);
  await meta;
  return file;
}

/** Builds loaders over the given IO. The app uses the module exports; tests pass a fake IO. */
export function createDataLoaders(io: DataIo = browserIo): DataLoaders {
  const meta = cell<Meta>();
  const players = cell<PlayersFile>();
  const teams = cell<TeamsFile>();
  const field = cell<FieldFile>();
  const league = cell<League>();
  const sim = cell<SimFile>();
  const units = cell<UnitsFile>();
  const eraIndex = cell<EraIndex>();
  const eraPlayers = cell<EraPlayersFile>();
  const fit = cell<FitFile>();
  const draws = cell<Draws>();
  const eraSeasons = new Map<string, Cell<EraSeason>>();
  const seasonIndex = cell<SeasonIndex>();
  const seasonFiles = new Map<string, Cell<SeasonFile>>();

  // Every file other than meta.json is requested alongside meta and only handed back once meta
  // has passed (see behindMeta), so a version mismatch is the error reported even when another
  // file's request also fails. A file whose name or parsing needs meta waits for it instead.
  const loadMeta = (): Promise<Meta> =>
    memo(meta, async () => parseMeta(await readJson(io, "meta.json")));
  const loadPlayers = (): Promise<PlayersFile> =>
    memo(players, async () => {
      const drawCount = (await loadMeta()).drawsFile.players;
      return parsePlayers(await readJson(io, "players.json"), drawCount);
    });
  const loadTeams = (): Promise<TeamsFile> =>
    memo(teams, async () => {
      const meta = loadMeta();
      const [raw, known] = await Promise.all([
        behindMeta(meta, readJson(io, "teams.json")),
        behindMeta(meta, loadPlayers().then(playerTeams)),
      ]);
      return parseTeams(raw, known);
    });
  const loadField = (): Promise<FieldFile> =>
    memo(field, async () => {
      const meta = loadMeta();
      return parseField(await behindMeta(meta, readJson(io, "field.json")));
    });
  const loadLeague = (): Promise<League> =>
    memo(league, async () => {
      const meta = loadMeta();
      const raw = await behindMeta(meta, readJson(io, "league.json"));
      return parseLeague(raw, (await meta).ratings.draws);
    });
  const loadSim = (): Promise<SimFile> =>
    memo(sim, async () => {
      const meta = loadMeta();
      return parseSim(await behindMeta(meta, readJson(io, "sim.json")));
    });
  const loadUnits = (): Promise<UnitsFile> =>
    memo(units, async () => {
      const meta = loadMeta();
      const [raw, known, knownTeams] = await Promise.all([
        behindMeta(meta, readJson(io, "units.json")),
        behindMeta(meta, loadPlayers().then(playerIds)),
        behindMeta(meta, loadTeams().then(teamIds)),
      ]);
      return parseUnits(raw, known, knownTeams);
    });
  const loadEraIndex = (): Promise<EraIndex> =>
    memo(eraIndex, async () => {
      const meta = loadMeta();
      return parseEraIndex(await behindMeta(meta, readJson(io, "eras/index.json")));
    });
  const loadEraPlayers = (): Promise<EraPlayersFile> =>
    memo(eraPlayers, async () => {
      const seasonCount = (await loadEraIndex()).seasons.length;
      return parseEraPlayers(await readJson(io, "eras/players.json"), seasonCount);
    });
  const loadFit = (): Promise<FitFile> =>
    memo(fit, async () => {
      const meta = loadMeta();
      const [raw, known, knownTeams] = await Promise.all([
        behindMeta(meta, readJson(io, "fit.json")),
        behindMeta(meta, loadPlayers().then(playerIds)),
        behindMeta(meta, loadTeams().then(teamIds)),
      ]);
      return parseFit(raw, known, knownTeams);
    });
  const loadEraSeason = (season: string): Promise<EraSeason> => {
    const file = `eras/${season}.json`;
    let slot = eraSeasons.get(season);
    if (!slot) {
      slot = cell<EraSeason>();
      eraSeasons.set(season, slot);
    }
    return memo(slot, async () => {
      const index = await loadEraIndex();
      if (!index.seasons.includes(season)) {
        throw new DataError("missing", file, `${season} is not in the era data.`);
      }
      return parseEraSeason(await readJson(io, file), season);
    });
  };
  const loadDraws = (): Promise<Draws> =>
    memo(draws, async () => readDraws(io, await loadMeta()));
  const loadSeasonIndex = (): Promise<SeasonIndex> =>
    memo(seasonIndex, async () => {
      const meta = loadMeta();
      return parseSeasonIndex(await behindMeta(meta, readJson(io, "seasons/index.json")));
    });
  // As loadEraSeason: a season the index does not list is refused before its file is asked for.
  const loadSeason = (season: string): Promise<SeasonFile> => {
    const file = `seasons/${season}.json`;
    let slot = seasonFiles.get(season);
    if (!slot) {
      slot = cell<SeasonFile>();
      seasonFiles.set(season, slot);
    }
    return memo(slot, async () => {
      const index = await loadSeasonIndex();
      if (!index.seasons.includes(season)) {
        throw new DataError("missing", file, `${season} is not in the season data.`);
      }
      const [raw, known] = await Promise.all([
        readJson(io, file),
        loadPlayers().then(playerIds),
      ]);
      return parseSeason(raw, season, known);
    });
  };

  return {
    loadMeta,
    loadPlayers,
    loadTeams,
    loadField,
    loadLeague,
    loadSim,
    loadUnits,
    loadEraIndex,
    loadEraSeason,
    loadEraPlayers,
    loadFit,
    loadDraws,
    loadSeasonIndex,
    loadSeason,
  };
}

const defaultLoaders = createDataLoaders();

export const loadMeta = defaultLoaders.loadMeta;
export const loadPlayers = defaultLoaders.loadPlayers;
export const loadTeams = defaultLoaders.loadTeams;
export const loadField = defaultLoaders.loadField;
export const loadLeague = defaultLoaders.loadLeague;
export const loadSim = defaultLoaders.loadSim;
export const loadUnits = defaultLoaders.loadUnits;
export const loadEraIndex = defaultLoaders.loadEraIndex;
export const loadEraSeason = defaultLoaders.loadEraSeason;
export const loadEraPlayers = defaultLoaders.loadEraPlayers;
export const loadFit = defaultLoaders.loadFit;
export const loadDraws = defaultLoaders.loadDraws;
export const loadSeasonIndex = defaultLoaders.loadSeasonIndex;
export const loadSeason = defaultLoaders.loadSeason;

// ---------------------------------------------------------------- fetching

async function fetchFile(io: DataIo, file: string): Promise<Response> {
  let response: Response;
  try {
    response = await io.fetch(DATA_BASE + file);
  } catch (cause) {
    throw new DataError("network", file, `${file} could not be loaded. Check the connection.`, {
      cause,
    });
  }
  if (response.status === 404) {
    throw new DataError("missing", file, `${file} is not on the site.`);
  }
  if (!response.ok) {
    throw new DataError("network", file, `${file} failed to load (status ${response.status}).`);
  }
  return response;
}

async function readJson(io: DataIo, file: string): Promise<unknown> {
  const response = await fetchFile(io, file);
  let text: string;
  try {
    text = await response.text();
  } catch (cause) {
    throw new DataError("network", file, `${file} stopped loading part way through.`, { cause });
  }
  const value: unknown = parseJsonText(text, file);
  return value;
}

function parseJsonText(text: string, file: string): unknown {
  try {
    const value: unknown = JSON.parse(text);
    return value;
  } catch (cause) {
    throw new DataError("invalid", file, `${file} is not valid JSON.`, { cause });
  }
}

async function readDraws(io: DataIo, meta: Meta): Promise<Draws> {
  const { file, players, draws, scale } = meta.drawsFile;
  const response = await fetchFile(io, file);
  let buffer: ArrayBuffer;
  try {
    buffer = await response.arrayBuffer();
  } catch (cause) {
    throw new DataError("network", file, `${file} stopped loading part way through.`, { cause });
  }
  const expected = players * draws * 4;
  if (buffer.byteLength !== expected) {
    throw new DataError(
      "invalid",
      file,
      `${file} should be ${expected} bytes, found ${buffer.byteLength}.`,
    );
  }
  return decodeDraws(buffer, players, draws, scale);
}

/** Each player column holds B offence values, then B defence values, little-endian Int16. */
export function decodeDraws(
  buffer: ArrayBuffer,
  players: number,
  draws: number,
  scale: number,
): Draws {
  const view = new DataView(buffer);
  const offence: Float64Array[] = [];
  const defence: Float64Array[] = [];
  for (let k = 0; k < players; k += 1) {
    const o = new Float64Array(draws);
    const d = new Float64Array(draws);
    const start = k * 2 * draws;
    for (let b = 0; b < draws; b += 1) {
      o[b] = view.getInt16((start + b) * 2, true) * scale;
      d[b] = view.getInt16((start + draws + b) * 2, true) * scale;
    }
    offence.push(o);
    defence.push(d);
  }
  return { draws, offence, defence };
}

// ---------------------------------------------------------------- field readers

type Obj = Record<string, unknown>;

function isObject(value: unknown): value is Obj {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Reads one file's values. Every failure names the file and the path that is wrong. */
class Reader {
  constructor(readonly file: string) {}

  error(path: string, expected: string): DataError {
    return new DataError("invalid", this.file, `${this.file}: ${path} should be ${expected}.`);
  }

  fail(path: string, expected: string): never {
    throw this.error(path, expected);
  }

  obj(value: unknown, path: string): Obj {
    if (!isObject(value)) throw this.error(path, "an object");
    return value;
  }

  field(object: Obj, key: string, path: string): unknown {
    if (!(key in object)) this.fail(`${path}.${key}`, "present");
    return object[key];
  }

  num(value: unknown, path: string): number {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw this.error(path, "a finite number");
    }
    return value;
  }

  nonNeg(value: unknown, path: string): number {
    const n = this.num(value, path);
    if (n < 0) this.fail(path, "zero or more");
    return n;
  }

  share(value: unknown, path: string): number {
    const n = this.num(value, path);
    if (n < 0 || n > 1) this.fail(path, "between 0 and 1");
    return n;
  }

  positive(value: unknown, path: string): number {
    const n = this.num(value, path);
    if (n <= 0) this.fail(path, "above zero");
    return n;
  }

  int(value: unknown, path: string): number {
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw this.error(path, "a whole number");
    }
    return value;
  }

  positiveInt(value: unknown, path: string): number {
    const n = this.int(value, path);
    if (n <= 0) this.fail(path, "a whole number above zero");
    return n;
  }

  str(value: unknown, path: string): string {
    if (typeof value !== "string") throw this.error(path, "text");
    return value;
  }

  bool(value: unknown, path: string): boolean {
    if (typeof value !== "boolean") throw this.error(path, "true or false");
    return value;
  }

  list(value: unknown, path: string, length?: number): unknown[] {
    if (!Array.isArray(value)) throw this.error(path, "a list");
    if (length !== undefined && value.length !== length) {
      this.fail(path, `a list of ${length} items, found ${value.length}`);
    }
    return value;
  }

  numbers(value: unknown, path: string, length?: number): number[] {
    return this.list(value, path, length).map((v, i) => this.num(v, `${path}[${i}]`));
  }

  strings(value: unknown, path: string, length?: number): string[] {
    return this.list(value, path, length).map((v, i) => this.str(v, `${path}[${i}]`));
  }

  /** A list that must hold at least one item; `expected` names the item for the message. */
  nonEmpty<T>(items: T[], path: string, expected: string): T[] {
    if (items.length === 0) this.fail(path, `at least one ${expected}`);
    return items;
  }

  nullable<T>(value: unknown, path: string, read: (v: unknown, p: string) => T): T | null {
    return value === null ? null : read(value, path);
  }

  oneOf<T extends string>(value: unknown, path: string, options: readonly T[]): T {
    const found = options.find((option) => option === value);
    if (found === undefined) this.fail(path, `one of ${options.join(", ")}`);
    return found;
  }

  unique<T>(values: readonly T[], path: string): void {
    if (new Set(values).size !== values.length) this.fail(path, "unique");
  }
}

const POSITIONS: readonly Position[] = ["G", "F", "C", "G-F", "F-G", "F-C", "C-F"];
const TIERS: readonly Tier[] = ["pbp", "rotation", "box", "shot zones", "tracking", "play types"];
const VERDICTS: readonly Verdict[] = ["beats", "ties", "loses"];
const TOOL_PAGES: readonly ToolPage[] = ["team", "swap", "fit", "eras", "simulator", "trade"];
const TEST_STATS: readonly (EraStat | "fg3_pct")[] = [...ERA_STATS, "fg3_pct"];
const CURVE_BASES: readonly UsageCurve["basis"][] = ["linear", "quadratic", "spline"];
const LINEUP_VERDICTS: readonly SimFile["lineupCheck"]["verdict"][] = ["sampled_ok", "sampled_worse"];
const CONFERENCES: readonly Conference[] = ["East", "West"];
/** asOf: a calendar date, written YYYY-MM-DD. The check is the shape, not whether the day exists. */
const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

function playerIds(file: PlayersFile): ReadonlySet<number> {
  return new Set(file.players.map((p) => p.id));
}

/** Each player's teams of the latest season, by player id. */
type PlayerTeams = ReadonlyMap<number, readonly number[]>;

function playerTeams(file: PlayersFile): PlayerTeams {
  return new Map(file.players.map((p) => [p.id, p.teams]));
}

function teamIds(file: TeamsFile): ReadonlySet<number> {
  return new Set(file.teams.map((t) => t.id));
}

// ---------------------------------------------------------------- meta

function readProvenance(r: Reader, value: unknown, path: string): Provenance {
  const o = r.obj(value, path);
  const trainSeasons = r.strings(r.field(o, "trainSeasons", path), `${path}.trainSeasons`, 2);
  return {
    tiers: r.nonEmpty(
      r
        .list(r.field(o, "tiers", path), `${path}.tiers`)
        .map((t, i) => r.oneOf(t, `${path}.tiers[${i}]`, TIERS)),
      `${path}.tiers`,
      "tier",
    ),
    trainSeasons: [trainSeasons[0] ?? "", trainSeasons[1] ?? ""],
    seed: r.int(r.field(o, "seed", path), `${path}.seed`),
    gitCommit: r.str(r.field(o, "gitCommit", path), `${path}.gitCommit`),
  };
}

function readCoverage(r: Reader, value: unknown, path: string): Coverage {
  const o = r.obj(value, path);
  return {
    what: r.str(r.field(o, "what", path), `${path}.what`),
    held: r.int(r.field(o, "held", path), `${path}.held`),
    n: r.int(r.field(o, "n", path), `${path}.n`),
    coverage: r.share(r.field(o, "coverage", path), `${path}.coverage`),
    nominal: r.share(r.field(o, "nominal", path), `${path}.nominal`),
  };
}

function readTest(r: Reader, value: unknown, path: string): TestResult {
  const o = r.obj(value, path);
  const str = (key: string): string => r.str(r.field(o, key, path), `${path}.${key}`);
  const num = (key: string): number => r.num(r.field(o, key, path), `${path}.${key}`);
  return {
    key: str("key"),
    // An empty list is valid: the test is shown only on the testing page.
    pages: r
      .list(r.field(o, "pages", path), `${path}.pages`)
      .map((p, i) => r.oneOf(p, `${path}.pages[${i}]`, TOOL_PAGES)),
    stat: r.nullable(r.field(o, "stat", path), `${path}.stat`, (v, p) => r.oneOf(v, p, TEST_STATS)),
    model: str("model"),
    target: str("target"),
    baseline: str("baseline"),
    metric: str("metric"),
    modelScore: num("modelScore"),
    baselineScore: num("baselineScore"),
    z: num("z"),
    verdict: r.oneOf(r.field(o, "verdict", path), `${path}.verdict`, VERDICTS),
    n: r.int(r.field(o, "n", path), `${path}.n`),
    heldout: str("heldout"),
  };
}

/** The learned shrink: its interval must hold the factor, and both held-out errors are positive. */
function readShrink(r: Reader, value: unknown, path: string): Meta["shrink"] {
  const o = r.obj(value, path);
  const factor = r.positive(r.field(o, "factor", path), `${path}.factor`);
  const lo = r.num(r.field(o, "lo", path), `${path}.lo`);
  const hi = r.num(r.field(o, "hi", path), `${path}.hi`);
  if (!(lo <= factor && factor <= hi)) r.fail(`${path}.factor`, "between lo and hi");
  const heldout = r.obj(r.field(o, "heldout", path), `${path}.heldout`);
  return {
    factor,
    lo,
    hi,
    n: r.positiveInt(r.field(o, "n", path), `${path}.n`),
    heldout: {
      before: r.positive(r.field(heldout, "before", `${path}.heldout`), `${path}.heldout.before`),
      after: r.positive(r.field(heldout, "after", `${path}.heldout`), `${path}.heldout.after`),
      n: r.positiveInt(r.field(heldout, "n", `${path}.heldout`), `${path}.heldout.n`),
    },
  };
}

export function parseMeta(raw: unknown): Meta {
  const r = new Reader("meta.json");
  const o = r.obj(raw, "meta");
  const version = r.int(r.field(o, "version", "meta"), "meta.version");
  if (version !== CONTRACT_VERSION) {
    throw new DataError(
      "version",
      "meta.json",
      `The data is contract version ${version}; this site needs version ${CONTRACT_VERSION}.`,
    );
  }
  const ratingsRaw = r.obj(r.field(o, "ratings", "meta"), "meta.ratings");
  const provenance = readProvenance(r, ratingsRaw, "meta.ratings");
  const drawsRaw = r.obj(r.field(o, "drawsFile", "meta"), "meta.drawsFile");
  const drawsFile = {
    file: r.str(r.field(drawsRaw, "file", "meta.drawsFile"), "meta.drawsFile.file"),
    players: r.int(r.field(drawsRaw, "players", "meta.drawsFile"), "meta.drawsFile.players"),
    draws: r.positiveInt(r.field(drawsRaw, "draws", "meta.drawsFile"), "meta.drawsFile.draws"),
    scale: r.positive(r.field(drawsRaw, "scale", "meta.drawsFile"), "meta.drawsFile.scale"),
  };
  const ratingsDraws = r.positiveInt(r.field(ratingsRaw, "draws", "meta.ratings"), "meta.ratings.draws");
  if (ratingsDraws !== drawsFile.draws) {
    r.fail("meta.ratings.draws", `the same as meta.drawsFile.draws (${drawsFile.draws})`);
  }
  const covRaw = r.obj(r.field(o, "coverage", "meta"), "meta.coverage");
  const styleRaw = r.obj(r.field(o, "styleTest", "meta"), "meta.styleTest");
  if (r.field(styleRaw, "used", "meta.styleTest") !== false) {
    r.fail("meta.styleTest.used", "false");
  }
  const provRaw = r.obj(r.field(o, "provenance", "meta"), "meta.provenance");
  const ratingsFields = r.obj(ratingsRaw, "meta.ratings");
  const tests = r
    .list(r.field(o, "tests", "meta"), "meta.tests")
    .map((t, i) => readTest(r, t, `meta.tests[${i}]`));
  r.unique(
    tests.map((t) => t.key),
    "meta.tests keys",
  );
  return {
    version,
    latestSeason: r.str(r.field(o, "latestSeason", "meta"), "meta.latestSeason"),
    ratings: {
      ...provenance,
      lambda: r.num(r.field(ratingsFields, "lambda", "meta.ratings"), "meta.ratings.lambda"),
      draws: ratingsDraws,
      includesHeldout: r.bool(
        r.field(ratingsFields, "includesHeldout", "meta.ratings"),
        "meta.ratings.includesHeldout",
      ),
      testedThrough: r.str(
        r.field(ratingsFields, "testedThrough", "meta.ratings"),
        "meta.ratings.testedThrough",
      ),
    },
    drawsFile,
    coverage: {
      net: readCoverage(r, r.field(covRaw, "net", "meta.coverage"), "meta.coverage.net"),
      ortg: readCoverage(r, r.field(covRaw, "ortg", "meta.coverage"), "meta.coverage.ortg"),
      drtg: readCoverage(r, r.field(covRaw, "drtg", "meta.coverage"), "meta.coverage.drtg"),
      netBefore: readCoverage(
        r,
        r.field(covRaw, "netBefore", "meta.coverage"),
        "meta.coverage.netBefore",
      ),
      change: readCoverage(r, r.field(covRaw, "change", "meta.coverage"), "meta.coverage.change"),
      changeWithSeason: readCoverage(
        r,
        r.field(covRaw, "changeWithSeason", "meta.coverage"),
        "meta.coverage.changeWithSeason",
      ),
      margin: readCoverage(r, r.field(covRaw, "margin", "meta.coverage"), "meta.coverage.margin"),
    },
    tests,
    shrink: readShrink(r, r.field(o, "shrink", "meta"), "meta.shrink"),
    simulatorUsageMissing: r.share(
      r.field(o, "simulatorUsageMissing", "meta"),
      "meta.simulatorUsageMissing",
    ),
    styleTest: {
      difference: r.num(r.field(styleRaw, "difference", "meta.styleTest"), "meta.styleTest.difference"),
      z: r.num(r.field(styleRaw, "z", "meta.styleTest"), "meta.styleTest.z"),
      used: false,
    },
    provenance: {
      projection: readProvenance(r, r.field(provRaw, "projection", "meta.provenance"), "meta.provenance.projection"),
      simulator: readProvenance(r, r.field(provRaw, "simulator", "meta.provenance"), "meta.provenance.simulator"),
      era: readProvenance(r, r.field(provRaw, "era", "meta.provenance"), "meta.provenance.era"),
      fit: readProvenance(r, r.field(provRaw, "fit", "meta.provenance"), "meta.provenance.fit"),
    },
  };
}

// ---------------------------------------------------------------- players, teams, field

function readPlayer(r: Reader, value: unknown, path: string, drawCount: number): Player {
  const o = r.obj(value, path);
  const draw = r.nullable(r.field(o, "draw", path), `${path}.draw`, (v, p) => r.int(v, p));
  if (draw !== null && (draw < 0 || draw >= drawCount)) {
    r.fail(`${path}.draw`, `between 0 and ${drawCount - 1}`);
  }
  const o1 = r.nullable(r.field(o, "o", path), `${path}.o`, (v, p) => r.num(v, p));
  const d1 = r.nullable(r.field(o, "d", path), `${path}.d`, (v, p) => r.num(v, p));
  const rated = draw !== null;
  if (rated !== (o1 !== null) || rated !== (d1 !== null)) {
    r.fail(path, "rated players have draw, o and d; unrated players have none of them");
  }
  const usg = r.nullable(r.field(o, "usg", path), `${path}.usg`, (v, p) => r.num(v, p));
  const shot = r.nullable(r.field(o, "shot", path), `${path}.shot`, (v, p) => r.num(v, p));
  for (const [key, share] of [["usg", usg], ["shot", shot]] as const) {
    if (share !== null && (share < 0 || share > 1)) r.fail(`${path}.${key}`, "between 0 and 1");
  }
  const teams = r
    .list(r.field(o, "teams", path), `${path}.teams`)
    .map((t, i) => r.int(t, `${path}.teams[${i}]`));
  r.unique(teams, `${path}.teams`);
  return {
    id: r.int(r.field(o, "id", path), `${path}.id`),
    name: r.str(r.field(o, "name", path), `${path}.name`),
    pos: r.nullable(r.field(o, "pos", path), `${path}.pos`, (v, p) => r.oneOf(v, p, POSITIONS)),
    lastSeason: r.str(r.field(o, "lastSeason", path), `${path}.lastSeason`),
    teams,
    draw,
    o: o1,
    d: d1,
    poss: r.nullable(r.field(o, "poss", path), `${path}.poss`, (v, p) => r.num(v, p)),
    usg,
    shot,
  };
}

export function parsePlayers(raw: unknown, drawCount: number): PlayersFile {
  const r = new Reader("players.json");
  const rows = r.list(r.field(r.obj(raw, "players"), "players", "players"), "players.players");
  const players = rows.map((row, i) => readPlayer(r, row, `players[${i}]`, drawCount));
  r.unique(
    players.map((p) => p.id),
    "players ids",
  );
  const columns = players.flatMap((p) => (p.draw === null ? [] : [p.draw]));
  if (columns.length !== drawCount) {
    r.fail("players", `${drawCount} rated players, one per draw column (found ${columns.length})`);
  }
  r.unique(columns, "players draw columns");
  return { players };
}

function readSlot(
  r: Reader, value: unknown, path: string, teamId: number, known: PlayerTeams,
): Slot {
  const o = r.obj(value, path);
  const playerId = r.int(r.field(o, "playerId", path), `${path}.playerId`);
  const teams = known.get(playerId);
  if (!teams) r.fail(`${path}.playerId`, "a player in players.json");
  if (!teams.includes(teamId)) {
    r.fail(`${path}.playerId`, `a player who lists team ${teamId} in players.json`);
  }
  const minutes = r.num(r.field(o, "minutes", path), `${path}.minutes`);
  if (minutes < 0 || minutes > MAX_MINUTES) r.fail(`${path}.minutes`, "from 0 to 48");
  return { playerId, minutes };
}

/** A roster: each player once, and the minutes add to the team total. */
function rosterOf(
  r: Reader,
  o: Obj,
  path: string,
  readSlotAt: (value: unknown, slotPath: string) => Slot,
): Slot[] {
  const roster = r
    .list(r.field(o, "roster", path), `${path}.roster`)
    .map((s, i) => readSlotAt(s, `${path}.roster[${i}]`));
  r.unique(
    roster.map((s) => s.playerId),
    `${path}.roster`,
  );
  const total = roster.reduce((sum, s) => sum + s.minutes, 0);
  if (Math.abs(total - TEAM_MINUTES) > MINUTES_TOLERANCE) {
    r.fail(`${path}.roster`, `minutes adding to ${TEAM_MINUTES} (found ${total.toFixed(2)})`);
  }
  return roster;
}

function readTeam(r: Reader, value: unknown, path: string, known: PlayerTeams): Team {
  const o = r.obj(value, path);
  const id = r.int(r.field(o, "id", path), `${path}.id`);
  const roster = rosterOf(r, o, path, (s, slotPath) => readSlot(r, s, slotPath, id, known));
  return {
    id,
    abbr: r.str(r.field(o, "abbr", path), `${path}.abbr`),
    city: r.str(r.field(o, "city", path), `${path}.city`),
    name: r.str(r.field(o, "name", path), `${path}.name`),
    pace: r.positive(r.field(o, "pace", path), `${path}.pace`),
    roster,
  };
}

/** `known` holds each player's own team list, so the two files are checked against each other. */
export function parseTeams(raw: unknown, known: PlayerTeams): TeamsFile {
  const r = new Reader("teams.json");
  const o = r.obj(raw, "teams");
  const teams = r
    .list(r.field(o, "teams", "teams"), "teams.teams")
    .map((t, i) => readTeam(r, t, `teams.teams[${i}]`, known));
  r.unique(
    teams.map((t) => t.id),
    "teams ids",
  );
  const ids = new Set(teams.map((t) => t.id));
  for (const [player, listed] of known) {
    const stray = listed.find((id) => !ids.has(id));
    if (stray !== undefined) {
      new Reader("players.json").fail(
        `player ${player} teams`,
        `teams in teams.json (found ${stray})`,
      );
    }
  }
  const asOf = r.str(r.field(o, "asOf", "teams"), "teams.asOf");
  if (!ISO_DATE.test(asOf)) r.fail("teams.asOf", "a date as YYYY-MM-DD");
  return { season: r.str(r.field(o, "season", "teams"), "teams.season"), asOf, teams };
}

function readFieldPoint(r: Reader, value: unknown, path: string): FieldPoint {
  const o = r.obj(value, path);
  return {
    season: r.str(r.field(o, "season", path), `${path}.season`),
    teamId: r.int(r.field(o, "teamId", path), `${path}.teamId`),
    abbr: r.str(r.field(o, "abbr", path), `${path}.abbr`),
    name: r.str(r.field(o, "name", path), `${path}.name`),
    net: r.num(r.field(o, "net", path), `${path}.net`),
    ortg: r.num(r.field(o, "ortg", path), `${path}.ortg`),
    drtg: r.num(r.field(o, "drtg", path), `${path}.drtg`),
  };
}

export function parseField(raw: unknown): FieldFile {
  const r = new Reader("field.json");
  const rows = r.list(r.field(r.obj(raw, "field"), "seasons", "field"), "field.seasons");
  return { seasons: rows.map((row, i) => readFieldPoint(r, row, `field.seasons[${i}]`)) };
}

// ---------------------------------------------------------------- seasons

/**
 * seasons/index.json. Seasons are unique and newest first; the test's held count cannot be more
 * than its number of cases.
 */
export function parseSeasonIndex(raw: unknown): SeasonIndex {
  const r = new Reader("seasons/index.json");
  const o = r.obj(raw, "seasons");
  const seasons = r.nonEmpty(
    r.strings(r.field(o, "seasons", "seasons"), "seasons.seasons"),
    "seasons.seasons",
    "season",
  );
  r.unique(seasons, "seasons.seasons");
  // Labels such as 2025-26 sort by date as text, so newest first means each is smaller than the last.
  if (seasons.some((season, i) => i > 0 && season >= (seasons[i - 1] ?? season))) {
    r.fail("seasons.seasons", "newest first");
  }
  const modelRaw = r.obj(r.field(o, "model", "seasons"), "seasons.model");
  const model = {
    hca: r.num(r.field(modelRaw, "hca", "seasons.model"), "seasons.model.hca"),
    sigma: r.positive(r.field(modelRaw, "sigma", "seasons.model"), "seasons.model.sigma"),
    missSd: r.nonNeg(r.field(modelRaw, "missSd", "seasons.model"), "seasons.model.missSd"),
    sims: r.positiveInt(r.field(modelRaw, "sims", "seasons.model"), "seasons.model.sims"),
    seed: r.int(r.field(modelRaw, "seed", "seasons.model"), "seasons.model.seed"),
  };
  const testRaw = r.obj(r.field(o, "test", "seasons"), "seasons.test");
  const test = {
    rmse: r.nonNeg(r.field(testRaw, "rmse", "seasons.test"), "seasons.test.rmse"),
    baselineRmse: r.nonNeg(
      r.field(testRaw, "baselineRmse", "seasons.test"),
      "seasons.test.baselineRmse",
    ),
    z: r.num(r.field(testRaw, "z", "seasons.test"), "seasons.test.z"),
    verdict: r.oneOf(r.field(testRaw, "verdict", "seasons.test"), "seasons.test.verdict", VERDICTS),
    n: r.positiveInt(r.field(testRaw, "n", "seasons.test"), "seasons.test.n"),
    held: r.int(r.field(testRaw, "held", "seasons.test"), "seasons.test.held"),
    heldout: r.str(r.field(testRaw, "heldout", "seasons.test"), "seasons.test.heldout"),
  };
  if (test.held < 0 || test.held > test.n) {
    r.fail("seasons.test.held", `from 0 to seasons.test.n (${test.n})`);
  }
  return { seasons, model, test };
}

function readRecord(r: Reader, value: unknown, path: string): { w: number; l: number } {
  const o = r.obj(value, path);
  const w = r.int(r.field(o, "w", path), `${path}.w`);
  const l = r.int(r.field(o, "l", path), `${path}.l`);
  if (w < 0 || l < 0) r.fail(path, "wins and losses of zero or more");
  return { w, l };
}

/**
 * A slot of a past season. Unlike teams.json, the player need not list this team in players.json,
 * which is only about the newest season; the player must still be in the data.
 */
function readSeasonSlot(r: Reader, value: unknown, path: string, known: ReadonlySet<number>): Slot {
  const o = r.obj(value, path);
  const playerId = r.int(r.field(o, "playerId", path), `${path}.playerId`);
  if (!known.has(playerId)) r.fail(`${path}.playerId`, "a player in players.json");
  const minutes = r.num(r.field(o, "minutes", path), `${path}.minutes`);
  if (minutes < 0 || minutes > MAX_MINUTES) r.fail(`${path}.minutes`, "from 0 to 48");
  return { playerId, minutes };
}

function readSeasonTeam(
  r: Reader,
  value: unknown,
  path: string,
  known: ReadonlySet<number>,
): SeasonTeam {
  const o = r.obj(value, path);
  const roster = rosterOf(r, o, path, (s, slotPath) => readSeasonSlot(r, s, slotPath, known));
  return {
    id: r.int(r.field(o, "id", path), `${path}.id`),
    abbr: r.str(r.field(o, "abbr", path), `${path}.abbr`),
    city: r.str(r.field(o, "city", path), `${path}.city`),
    name: r.str(r.field(o, "name", path), `${path}.name`),
    pace: r.positive(r.field(o, "pace", path), `${path}.pace`),
    roster,
    conf: r.oneOf(r.field(o, "conf", path), `${path}.conf`, CONFERENCES),
    record: r.nullable(r.field(o, "record", path), `${path}.record`, (v, p) => readRecord(r, v, p)),
  };
}

/** seasons/<season>.json. `known` holds the player ids of players.json. */
export function parseSeason(raw: unknown, season: string, known: ReadonlySet<number>): SeasonFile {
  const r = new Reader(`seasons/${season}.json`);
  const o = r.obj(raw, "season");
  if (r.str(r.field(o, "season", "season"), "season.season") !== season) {
    r.fail("season.season", season);
  }
  const teams = r.nonEmpty(
    r
      .list(r.field(o, "teams", "season"), "season.teams")
      .map((t, i) => readSeasonTeam(r, t, `season.teams[${i}]`, known)),
    "season.teams",
    "team",
  );
  r.unique(
    teams.map((t) => t.id),
    "season.teams ids",
  );
  const games = r
    .list(r.field(o, "games", "season"), "season.games")
    .map((row, i): [number, number] => {
      const path = `season.games[${i}]`;
      const [homeValue, awayValue] = r.list(row, path, 2);
      const home = r.int(homeValue, `${path}[0]`);
      const away = r.int(awayValue, `${path}[1]`);
      for (const [position, at] of [[home, `${path}[0]`], [away, `${path}[1]`]] as const) {
        if (position < 0 || position >= teams.length) {
          r.fail(at, `a team position from 0 to ${teams.length - 1}`);
        }
      }
      if (home === away) r.fail(path, "two different teams");
      return [home, away];
    });
  return { season, teams, games };
}

// ---------------------------------------------------------------- league, sim, units

function readCurve(r: Reader, value: unknown, path: string): UsageCurve {
  const o = r.obj(value, path);
  const basis = r.oneOf(r.field(o, "basis", path), `${path}.basis`, CURVE_BASES);
  const knots = r.numbers(r.field(o, "knots", path), `${path}.knots`);
  const coef = r.numbers(r.field(o, "coef", path), `${path}.coef`);
  if (basis === "spline") {
    if (knots.length < 3) r.fail(`${path}.knots`, "at least three knots");
    knots.slice(1).forEach((k, i) => {
      if (k <= (knots[i] ?? Number.NEGATIVE_INFINITY)) {
        r.fail(`${path}.knots`, "strictly increasing");
      }
    });
    if (coef.length !== knots.length - 1) {
      r.fail(`${path}.coef`, `${knots.length - 1} values for ${knots.length} knots`);
    }
  } else {
    if (knots.length !== 0) r.fail(`${path}.knots`, "empty for this basis");
    const need = basis === "linear" ? 1 : 2;
    if (coef.length !== need) r.fail(`${path}.coef`, `${need} values`);
  }
  return {
    basis,
    center: r.num(r.field(o, "center", path), `${path}.center`),
    scale: r.positive(r.field(o, "scale", path), `${path}.scale`),
    knots,
    coef,
  };
}

/** A spread for ortg, drtg and net: each zero or more and finite. */
function readSpread(r: Reader, value: unknown, path: string): { ortg: number; drtg: number; net: number } {
  const o = r.obj(value, path);
  return {
    ortg: r.nonNeg(r.field(o, "ortg", path), `${path}.ortg`),
    drtg: r.nonNeg(r.field(o, "drtg", path), `${path}.drtg`),
    net: r.nonNeg(r.field(o, "net", path), `${path}.net`),
  };
}

export function parseLeague(raw: unknown, drawCount: number): League {
  const r = new Reader("league.json");
  const o = r.obj(raw, "league");
  return {
    season: r.str(r.field(o, "season", "league"), "league.season"),
    level: r.num(r.field(o, "level", "league"), "league.level"),
    home: r.num(r.field(o, "home", "league"), "league.home"),
    pace: r.positive(r.field(o, "pace", "league"), "league.pace"),
    oBar: r.num(r.field(o, "oBar", "league"), "league.oBar"),
    dBar: r.num(r.field(o, "dBar", "league"), "league.dBar"),
    oBarDraws: r.numbers(r.field(o, "oBarDraws", "league"), "league.oBarDraws", drawCount),
    dBarDraws: r.numbers(r.field(o, "dBarDraws", "league"), "league.dBarDraws", drawCount),
    noiseSd: readSpread(r, r.field(o, "noiseSd", "league"), "league.noiseSd"),
    missSd: readSpread(r, r.field(o, "missSd", "league"), "league.missSd"),
    changeMissSd: readSpread(r, r.field(o, "changeMissSd", "league"), "league.changeMissSd"),
    usage: readCurve(r, r.field(o, "usage", "league"), "league.usage"),
  };
}

export function parseSim(raw: unknown): SimFile {
  const r = new Reader("sim.json");
  const o = r.obj(raw, "sim");
  const pi = r.numbers(r.field(o, "pi", "sim"), "sim.pi", 5);
  for (const [i, p] of pi.entries()) {
    if (p < 0) r.fail(`sim.pi[${i}]`, "zero or more");
  }
  const total = pi.reduce((sum, p) => sum + p, 0);
  if (Math.abs(total - 1) > PI_TOLERANCE) r.fail("sim.pi", "adding to 1");
  const check = r.obj(r.field(o, "lineupCheck", "sim"), "sim.lineupCheck");
  return {
    pi: [pi[0] ?? 0, pi[1] ?? 0, pi[2] ?? 0, pi[3] ?? 0, pi[4] ?? 0],
    sims: r.positiveInt(r.field(o, "sims", "sim"), "sim.sims"),
    seed: r.int(r.field(o, "seed", "sim"), "sim.seed"),
    regulationMinutes: r.positive(r.field(o, "regulationMinutes", "sim"), "sim.regulationMinutes"),
    overtimeMinutes: r.positive(r.field(o, "overtimeMinutes", "sim"), "sim.overtimeMinutes"),
    maxOvertimes: r.nonNeg(r.field(o, "maxOvertimes", "sim"), "sim.maxOvertimes"),
    lineupCheck: {
      verdict: r.oneOf(
        r.field(check, "verdict", "sim.lineupCheck"),
        "sim.lineupCheck.verdict",
        LINEUP_VERDICTS,
      ),
      difference: r.num(r.field(check, "difference", "sim.lineupCheck"), "sim.lineupCheck.difference"),
      z: r.num(r.field(check, "z", "sim.lineupCheck"), "sim.lineupCheck.z"),
      n: r.nonNeg(r.field(check, "n", "sim.lineupCheck"), "sim.lineupCheck.n"),
      note: r.str(r.field(check, "note", "sim.lineupCheck"), "sim.lineupCheck.note"),
    },
  };
}

function readUnitTable(r: Reader, value: unknown, path: string, size: number): UnitTable {
  const o = r.obj(value, path);
  const fives = r.list(r.field(o, "fives", path), `${path}.fives`).map((row, i) => {
    const five = r.list(row, `${path}.fives[${i}]`, 5).map((x, j) => {
      const index = r.int(x, `${path}.fives[${i}][${j}]`);
      if (index < 0 || index >= size) r.fail(`${path}.fives[${i}][${j}]`, `a position from 0 to ${size - 1}`);
      return index;
    });
    r.unique(five, `${path}.fives[${i}]`);
    return five;
  });
  if (fives.length === 0) r.fail(`${path}.fives`, "at least one five");
  const weights = r.numbers(r.field(o, "weights", path), `${path}.weights`, fives.length);
  for (const [i, w] of weights.entries()) {
    if (w < 0) r.fail(`${path}.weights[${i}]`, "zero or more");
  }
  if (!weights.some((w) => w > 0)) r.fail(`${path}.weights`, "at least one above zero");
  return { fives, weights };
}

export function parseUnits(
  raw: unknown,
  known: ReadonlySet<number>,
  knownTeams: ReadonlySet<number>,
): UnitsFile {
  const r = new Reader("units.json");
  const o = r.obj(raw, "units");
  const teams = r.list(r.field(o, "teams", "units"), "units.teams").map((row, i) => {
    const path = `units.teams[${i}]`;
    const t = r.obj(row, path);
    const players = r.list(r.field(t, "players", path), `${path}.players`).map((p, j) => {
      const id = r.int(p, `${path}.players[${j}]`);
      if (!known.has(id)) r.fail(`${path}.players[${j}]`, "a player in players.json");
      return id;
    });
    r.unique(players, `${path}.players`);
    const teamId = r.int(r.field(t, "teamId", path), `${path}.teamId`);
    if (!knownTeams.has(teamId)) r.fail(`${path}.teamId`, "a team in teams.json");
    return {
      teamId,
      players,
      o: readUnitTable(r, r.field(t, "o", path), `${path}.o`, players.length),
      d: readUnitTable(r, r.field(t, "d", path), `${path}.d`, players.length),
    };
  });
  r.unique(
    teams.map((t) => t.teamId),
    "units.teams teamIds",
  );
  return { season: r.str(r.field(o, "season", "units"), "units.season"), teams };
}

// ---------------------------------------------------------------- eras

/** One value for each of the eleven stats, with a compile-time check that none is missing. */
function byStat<T>(read: (stat: EraStat) => T): Record<EraStat, T> {
  return {
    pts: read("pts"),
    fga: read("fga"),
    fg3a: read("fg3a"),
    fta: read("fta"),
    oreb: read("oreb"),
    dreb: read("dreb"),
    ast: read("ast"),
    stl: read("stl"),
    blk: read("blk"),
    tov: read("tov"),
    pf: read("pf"),
  } satisfies Record<EraStat, T>;
}

/** One stat's regression: every per-environment list has one value per ERA_ENV entry. */
function readEraModel(r: Reader, value: unknown, path: string): EraModel {
  const o = r.obj(value, path);
  const num = (key: string): number => r.num(r.field(o, key, path), `${path}.${key}`);
  const perEnv = (key: string, read: (v: unknown, p: string) => number): number[] =>
    r
      .list(r.field(o, key, path), `${path}.${key}`, ERA_ENV.length)
      .map((v, i) => read(v, `${path}.${key}[${i}]`));
  const varianceRaw = r.obj(r.field(o, "variance", path), `${path}.variance`);
  const term = (key: string): number =>
    r.nonNeg(r.field(varianceRaw, key, `${path}.variance`), `${path}.variance.${key}`);
  const variance = {
    const: term("const"),
    distance: term("distance"),
    invMinutes: term("invMinutes"),
    pointSq: term("pointSq"),
  };
  if (Object.values(variance).every((v) => v === 0)) {
    r.fail(`${path}.variance`, "at least one term above zero");
  }
  const qLo = num("qLo");
  const qHi = num("qHi");
  if (!(qLo < qHi)) r.fail(`${path}.qHi`, "above qLo");
  return {
    shift: num("shift"),
    stretch: num("stretch"),
    env: perEnv("env", (v, p) => r.num(v, p)),
    envRel: perEnv("envRel", (v, p) => r.num(v, p)),
    envSd: perEnv("envSd", (v, p) => r.positive(v, p)),
    meanSd: r.positive(r.field(o, "meanSd", path), `${path}.meanSd`),
    intercept: num("intercept"),
    slope: num("slope"),
    variance,
    qLo,
    qHi,
  };
}

/** The eras follow each other in season order, each starting the season after the last, and cover every season. */
function readEras(r: Reader, value: unknown, seasons: string[]): EraIndex["eras"] {
  const eras = r.list(value, "eras.eras").map((row, i) => {
    const e = r.obj(row, `eras.eras[${i}]`);
    return {
      id: r.int(r.field(e, "id", `eras.eras[${i}]`), `eras.eras[${i}].id`),
      first: r.str(r.field(e, "first", `eras.eras[${i}]`), `eras.eras[${i}].first`),
      last: r.str(r.field(e, "last", `eras.eras[${i}]`), `eras.eras[${i}].last`),
      label: r.str(r.field(e, "label", `eras.eras[${i}]`), `eras.eras[${i}].label`),
    };
  });
  let next = 0;
  eras.forEach((era, i) => {
    const first = seasons.indexOf(era.first);
    if (first !== next) {
      r.fail(`eras.eras[${i}].first`, "the season right after the previous era's last");
    }
    const last = seasons.indexOf(era.last);
    if (last < first) r.fail(`eras.eras[${i}].last`, "the same season as first or later");
    next = last + 1;
  });
  if (next !== seasons.length) r.fail("eras.eras", "a list covering every season in order");
  return eras;
}

/** The era distance matrix: n by n, symmetric, zero on the diagonal, and never negative. */
function readDistance(r: Reader, value: unknown, n: number): number[][] {
  const distance = r
    .list(value, "eras.three.distance", n)
    .map((row, i) => r.numbers(row, `eras.three.distance[${i}]`, n));
  distance.forEach((row, s) => {
    row.forEach((v, t) => {
      const mirror = distance[t]?.[s];
      if (mirror === undefined || Math.abs(v - mirror) > 1e-9) {
        r.fail(`eras.three.distance[${s}][${t}]`, "symmetric");
      }
      if (v < 0) r.fail(`eras.three.distance[${s}][${t}]`, "zero or more");
    });
    if (Math.abs(row[s] ?? 1) > 1e-12) r.fail(`eras.three.distance[${s}][${s}]`, "zero");
  });
  return distance;
}

export function parseEraIndex(raw: unknown): EraIndex {
  const r = new Reader("eras/index.json");
  const o = r.obj(raw, "eras");
  const seasons = r.strings(r.field(o, "seasons", "eras"), "eras.seasons");
  if (seasons.length === 0) r.fail("eras.seasons", "at least one season");
  r.unique(seasons, "eras.seasons");
  const n = seasons.length;
  const modelsRaw = r.obj(r.field(o, "models", "eras"), "eras.models");
  const meansRaw = r.obj(r.field(o, "means", "eras"), "eras.means");
  const maxRaw = r.obj(r.field(o, "actualMax", "eras"), "eras.actualMax");
  const threeRaw = r.obj(r.field(o, "three", "eras"), "eras.three");
  return {
    seasons,
    eras: readEras(r, r.field(o, "eras", "eras"), seasons),
    models: byStat((stat) =>
      readEraModel(r, r.field(modelsRaw, stat, "eras.models"), `eras.models.${stat}`),
    ),
    means: byStat((stat) =>
      r
        .list(r.field(meansRaw, stat, "eras.means"), `eras.means.${stat}`, n)
        .map((v, i) => r.positive(v, `eras.means.${stat}[${i}]`)),
    ),
    env: r
      .list(r.field(o, "env", "eras"), "eras.env", n)
      .map((row, i) => r.numbers(row, `eras.env[${i}]`, ERA_ENV.length)),
    actualMax: byStat((stat) =>
      r
        .list(r.field(maxRaw, stat, "eras.actualMax"), `eras.actualMax.${stat}`, n)
        .map((v, i) => r.nullable(v, `eras.actualMax.${stat}[${i}]`, (x, p) => r.num(x, p))),
    ),
    three: {
      intercept: r
        .list(r.field(threeRaw, "intercept", "eras.three"), "eras.three.intercept", n)
        .map((v, i) => r.nullable(v, `eras.three.intercept[${i}]`, (x, p) => r.num(x, p))),
      drift: r.nonNeg(r.field(threeRaw, "drift", "eras.three"), "eras.three.drift"),
      distance: readDistance(r, r.field(threeRaw, "distance", "eras.three"), n),
    },
  };
}

function readStatColumns(
  r: Reader,
  value: unknown,
  path: string,
  n: number,
  read: (x: unknown, p: string) => number,
): Partial<Record<EraStat, (number | null)[]>> {
  const o = r.obj(value, path);
  const out: Partial<Record<EraStat, (number | null)[]>> = {};
  for (const key of Object.keys(o)) {
    const stat = r.oneOf(key, path, ERA_STATS);
    out[stat] = r
      .list(o[key], `${path}.${key}`, n)
      .map((v, i) => r.nullable(v, `${path}.${key}[${i}]`, read));
  }
  return out;
}

function readThree(
  r: Reader,
  value: unknown,
  path: string,
): { median: number; lo: number; hi: number; attempts: number } | null {
  return r.nullable(value, path, (v, p) => {
    const o = r.obj(v, p);
    const median = r.num(r.field(o, "median", p), `${p}.median`);
    const lo = r.num(r.field(o, "lo", p), `${p}.lo`);
    const hi = r.num(r.field(o, "hi", p), `${p}.hi`);
    if (lo < 0 || hi > 1 || !(lo <= median && median <= hi)) {
      r.fail(p, "a range from 0 to 1 with lo <= median <= hi");
    }
    return { median, lo, hi, attempts: r.nonNeg(r.field(o, "attempts", p), `${p}.attempts`) };
  });
}

export function parseEraSeason(raw: unknown, season: string): EraSeason {
  const file = `eras/${season}.json`;
  const r = new Reader(file);
  const o = r.obj(raw, "era");
  const declared = r.str(r.field(o, "season", "era"), "era.season");
  if (declared !== season) r.fail("era.season", `${season}`);
  const ids = r
    .list(r.field(o, "ids", "era"), "era.ids")
    .map((v, i) => r.int(v, `era.ids[${i}]`));
  const n = ids.length;
  r.unique(ids, "era.ids");
  const names = r.strings(r.field(o, "names", "era"), "era.names", n);
  const total = readStatColumns(r, r.field(o, "total", "era"), "era.total", n, (x, p) =>
    r.nonNeg(x, p),
  );
  const games = r
    .list(r.field(o, "games", "era"), "era.games", n)
    .map((v, i) => r.positiveInt(v, `era.games[${i}]`));
  const gameMinutes = r
    .list(r.field(o, "gameMinutes", "era"), "era.gameMinutes", n)
    .map((v, i) => r.positive(v, `era.gameMinutes[${i}]`));
  const minutes = readStatColumns(r, r.field(o, "minutes", "era"), "era.minutes", n, (x, p) =>
    r.positive(x, p),
  );
  const statsOf = (columns: Partial<Record<EraStat, unknown>>): string =>
    Object.keys(columns).sort().join(",");
  if (statsOf(total) !== statsOf(minutes)) {
    r.fail("era.minutes", "the same stats as era.total");
  }
  for (const stat of ERA_STATS) {
    const totals = total[stat] ?? [];
    const mins = minutes[stat] ?? [];
    totals.forEach((value, i) => {
      if ((value === null) !== ((mins[i] ?? null) === null)) {
        r.fail(`era.total.${stat}[${i}]`, "null exactly where era.minutes is null");
      }
    });
  }
  const three = r
    .list(r.field(o, "three", "era"), "era.three", n)
    .map((v, i) => readThree(r, v, `era.three[${i}]`));
  return { season, ids, names, games, gameMinutes, total, minutes, three };
}

/** eras/players.json: ids unique and whole, season positions inside the index and ascending. */
export function parseEraPlayers(raw: unknown, seasonCount: number): EraPlayersFile {
  const r = new Reader("eras/players.json");
  const rows = r.list(r.field(r.obj(raw, "players"), "players", "players"), "players.players");
  const players = rows.map((row, i) => {
    const path = `players.players[${i}]`;
    const o = r.obj(row, path);
    const seasons = r.nonEmpty(
      r
        .list(r.field(o, "seasons", path), `${path}.seasons`)
        .map((v, j) => {
          const index = r.int(v, `${path}.seasons[${j}]`);
          if (index < 0 || index >= seasonCount) {
            r.fail(`${path}.seasons[${j}]`, `a season from 0 to ${seasonCount - 1}`);
          }
          return index;
        }),
      `${path}.seasons`,
      "season",
    );
    if (seasons.some((index, j) => j > 0 && index <= (seasons[j - 1] ?? index))) {
      r.fail(`${path}.seasons`, "ascending");
    }
    return {
      id: r.int(r.field(o, "id", path), `${path}.id`),
      name: r.str(r.field(o, "name", path), `${path}.name`),
      seasons,
    };
  });
  r.unique(
    players.map((p) => p.id),
    "players ids",
  );
  return { players };
}

// ---------------------------------------------------------------- system fit

export function parseFit(
  raw: unknown,
  knownPlayers: ReadonlySet<number>,
  knownTeams: ReadonlySet<number>,
): FitFile {
  const r = new Reader("fit.json");
  const o = r.obj(raw, "fit");
  const roles = r.strings(r.field(o, "roles", "fit"), "fit.roles");
  if (roles.length === 0) r.fail("fit.roles", "at least one role");
  const axesRaw = r.obj(r.field(o, "axes", "fit"), "fit.axes");
  const axes = {
    o: r.strings(r.field(axesRaw, "o", "fit.axes"), "fit.axes.o"),
    d: r.strings(r.field(axesRaw, "d", "fit.axes"), "fit.axes.d"),
  };
  const stats = r
    .list(r.field(o, "stats", "fit"), "fit.stats")
    .map((row, i) => readFitStat(r, row, `fit.stats[${i}]`, roles.length, axes));
  const teams = r.list(r.field(o, "teams", "fit"), "fit.teams").map((row, i) => {
    const path = `fit.teams[${i}]`;
    const t = r.obj(row, path);
    const teamId = r.int(r.field(t, "teamId", path), `${path}.teamId`);
    if (!knownTeams.has(teamId)) r.fail(`${path}.teamId`, "a team in teams.json");
    return {
      teamId,
      o: r.numbers(r.field(t, "o", path), `${path}.o`, axes.o.length),
      d: r.numbers(r.field(t, "d", path), `${path}.d`, axes.d.length),
    };
  });
  const players = r.list(r.field(o, "players", "fit"), "fit.players").map((row, i) => {
    const path = `fit.players[${i}]`;
    const p = r.obj(row, path);
    const membership = r.numbers(r.field(p, "roles", path), `${path}.roles`, roles.length);
    for (const [j, share] of membership.entries()) {
      if (share < 0) r.fail(`${path}.roles[${j}]`, "zero or more");
    }
    const total = membership.reduce((sum, share) => sum + share, 0);
    if (Math.abs(total - 1) > 1e-6) r.fail(`${path}.roles`, "adding to 1");
    const playerId = r.int(r.field(p, "playerId", path), `${path}.playerId`);
    if (!knownPlayers.has(playerId)) r.fail(`${path}.playerId`, "a player in players.json");
    const teamId = r.nullable(r.field(p, "teamId", path), `${path}.teamId`, (v, q) => {
      const id = r.int(v, q);
      if (!knownTeams.has(id)) r.fail(q, "a team in teams.json");
      return id;
    });
    return {
      playerId,
      season: r.str(r.field(p, "season", path), `${path}.season`),
      teamId,
      roles: membership,
    };
  });
  r.unique(
    players.map((p) => p.playerId),
    "fit.players ids",
  );
  return {
    season: r.str(r.field(o, "season", "fit"), "fit.season"),
    roles,
    axes,
    stats,
    teams,
    players,
  };
}

function readFitStat(
  r: Reader,
  value: unknown,
  path: string,
  roleCount: number,
  axes: { o: string[]; d: string[] },
): FitStat {
  const o = r.obj(value, path);
  const side = r.oneOf(r.field(o, "side", path), `${path}.side`, ["o", "d"] as const);
  const axisCount = side === "o" ? axes.o.length : axes.d.length;
  const terms = r.list(r.field(o, "terms", path), `${path}.terms`).map((t, j) => {
    const tp = `${path}.terms[${j}]`;
    const term = r.obj(t, tp);
    const role = r.int(r.field(term, "role", tp), `${tp}.role`);
    const axis = r.int(r.field(term, "axis", tp), `${tp}.axis`);
    if (role < 0 || role >= roleCount) r.fail(`${tp}.role`, `a role from 0 to ${roleCount - 1}`);
    if (axis < 0 || axis >= axisCount) r.fail(`${tp}.axis`, `an axis from 0 to ${axisCount - 1}`);
    return { role, axis };
  });
  const beta = r.numbers(r.field(o, "beta", path), `${path}.beta`, terms.length);
  const draws = r
    .list(r.field(o, "draws", path), `${path}.draws`)
    .map((row, b) => r.numbers(row, `${path}.draws[${b}]`, terms.length));
  if (draws.length === 0) r.fail(`${path}.draws`, "at least one draw");
  return {
    stat: r.oneOf(r.field(o, "stat", path), `${path}.stat`, ERA_STATS),
    side,
    terms,
    beta,
    draws,
  };
}
