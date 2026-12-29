/**
 * The data contract between the Python exporters and the site.
 *
 * Python writes these files into `web/public/data/`; the site only reads them. A change here is a
 * change to `CONTRACT_VERSION`, the exporters, the golden generator and the fixtures together.
 * A missing value is `null` or an absent key. It is never 0 and never a league average.
 */
export const CONTRACT_VERSION = 5;

export type Tier = "pbp" | "rotation" | "box" | "shot zones" | "tracking" | "play types";
export type Position = "G" | "F" | "C" | "G-F" | "F-G" | "F-C" | "C-F";
/** "beats", "ties" or "loses" against the named baseline: |z| < 1.96 is a tie. */
export type Verdict = "beats" | "ties" | "loses";
export type Conference = "East" | "West";

export interface Provenance {
  tiers: Tier[];
  trainSeasons: [first: string, last: string];
  seed: number;
  gitCommit: string;
}

export type ToolPage = "team" | "swap" | "fit" | "eras" | "simulator" | "trade";

/** One model-against-baseline result, read from a saved output. */
export interface TestResult {
  /** Stable key, unique in the list. Pages find a result by key, never by its text. */
  key: string;
  /** Tool pages that show this result. An empty list means it is shown only on the testing page. */
  pages: ToolPage[];
  /** The era stat it is about ("fg3_pct" for 3-point percentage), or null. */
  stat: EraStat | "fg3_pct" | null;
  model: string;
  target: string;
  baseline: string;
  metric: string;
  modelScore: number;
  baselineScore: number;
  z: number;
  verdict: Verdict;
  n: number;
  heldout: string;
}

/** How often a 95% range held the true value on held-out cases. */
export interface Coverage {
  what: string;
  held: number;
  n: number;
  coverage: number;
  nominal: number;
}

/** meta.json */
export interface Meta {
  version: number;
  latestSeason: string;
  ratings: Provenance & {
    lambda: number;
    draws: number;
    /** True when the ratings also use the two seasons the accuracy tests held out. */
    includesHeldout: boolean;
    /** Last training season of the ratings the accuracy tests used. */
    testedThrough: string;
  };
  drawsFile: { file: string; players: number; draws: number; scale: number };
  /**
   * `netBefore`: the same teams without the error allowance and without the pull toward the
   * average, on the current fit. `change`: season-to-season net changes
   * against the range the tools show; `changeWithSeason`: the same with a year's drift added.
   */
  coverage: {
    net: Coverage;
    ortg: Coverage;
    drtg: Coverage;
    netBefore: Coverage;
    change: Coverage;
    changeWithSeason: Coverage;
    margin: Coverage;
  };
  tests: TestResult[];
  /** Learned pull of every rating toward the league average. All exported ratings include it. */
  shrink: {
    factor: number;
    lo: number;
    hi: number;
    /** Team seasons it was learned on. */
    n: number;
    /** Held-out net rating error (root mean square) without and with it. */
    heldout: { before: number; after: number; n: number };
  };
  /** Share of held-out possessions whose five got no usage adjustment in the simulator's test. */
  simulatorUsageMissing: number;
  /**
   * Team-style terms against the same model without them, for the System fit page. `difference` is
   * the mean deviation without the style terms minus the same with them, and `z` its size in
   * standard errors. The one rule, as tests[].z: positive means the model with team style is
   * better; |z| below 1.96 is no clear difference. The real export: difference -0.1066, z -2.712,
   * so style lost.
   */
  styleTest: { difference: number; z: number; used: false };
  provenance: { projection: Provenance; simulator: Provenance; era: Provenance; fit: Provenance };
}

/** players.json: rated players first, in draw-column order, then unrated roster players (2025-26, then 2026-27). */
export interface PlayersFile {
  players: Player[];
}
export interface Player {
  id: number;
  name: string;
  pos: Position | null;
  lastSeason: string;
  /**
   * The 2026-27 team whose roster in teams.json he is on: one team, or none (an empty list). Every
   * roster slot in teams.json has its team here. He has no slot there while he has no minutes, and
   * a team here can have no slot for him when his minutes there round to 0.0.
   */
  teams: number[];
  /** Column in draws.bin; null when the player has no rating. */
  draw: number | null;
  /** Points per 100 possessions added on offence and saved on defence (both: higher is better). */
  o: number | null;
  d: number | null;
  poss: number | null;
  /** Usage as a fraction and attempt share of used possessions, latest season; null if unknown. */
  usg: number | null;
  shot: number | null;
}

/** teams.json */
export interface TeamsFile {
  season: string;
  /** ISO date (YYYY-MM-DD) the rosters were read. The site shows it; it is not a model input. */
  asOf: string;
  teams: Team[];
}
export interface Team {
  id: number;
  abbr: string;
  city: string;
  name: string;
  /** Possessions per game. */
  pace: number;
  /** Minutes per game scaled so that the team totals 240, largest first. */
  roster: Slot[];
}
export interface Slot {
  playerId: number;
  minutes: number;
}

/** seasons/index.json: the seasons that have a season file, and the season model and its test. */
export interface SeasonIndex {
  /** Newest first, unique. */
  seasons: string[];
  /** The fitted home advantage, game noise and rating miss the season model uses. Fixed, not refitted. */
  model: { hca: number; sigma: number; missSd: number; sims: number; seed: number };
  /**
   * The season model against its named baseline, on held-out seasons. `held` of `n` team seasons
   * had their real wins inside the 95% range.
   */
  test: {
    rmse: number;
    baselineRmse: number;
    z: number;
    verdict: Verdict;
    n: number;
    held: number;
    heldout: string;
  };
}

/** seasons/<season>.json: one season's teams, conferences, records and schedule. */
export interface SeasonFile {
  season: string;
  teams: SeasonTeam[];
  /** Regular-season games as [home, away], each a position in `teams`. */
  games: [home: number, away: number][];
}
export interface SeasonTeam extends Team {
  conf: Conference;
  /** Wins and losses; null while the season is not over. */
  record: { w: number; l: number } | null;
}

/** field.json: every real team season since 1996-97. */
export interface FieldFile {
  seasons: FieldPoint[];
}
export interface FieldPoint {
  season: string;
  teamId: number;
  abbr: string;
  name: string;
  net: number;
  ortg: number;
  drtg: number;
}

/** league.json: everything a projection needs besides the players. Arrays are one value per draw. */
export interface League {
  season: string;
  level: number;
  home: number;
  pace: number;
  /** Possession-weighted league sums for five players, point value and per draw. */
  oBar: number;
  dBar: number;
  oBarDraws: number[];
  dBarDraws: number[];
  /** Game luck in a team season rating. */
  noiseSd: { ortg: number; drtg: number; net: number };
  /** How far the model missed real teams beyond rating uncertainty and luck, learned from past seasons. */
  missSd: { ortg: number; drtg: number; net: number };
  /** The same for a change of players: sd of the miss per square root of sum((change in share)^2). */
  changeMissSd: { ortg: number; drtg: number; net: number };
  usage: UsageCurve;
}
export interface UsageCurve {
  basis: "linear" | "quadratic" | "spline";
  center: number;
  scale: number;
  knots: number[];
  coef: number[];
}

/** sim.json */
export interface SimFile {
  /** Probability of 0, 1, 2, 3 and 4 points on a possession. */
  pi: [number, number, number, number, number];
  sims: number;
  seed: number;
  regulationMinutes: number;
  overtimeMinutes: number;
  maxOvertimes: number;
  /**
   * Held-out check of lineups sampled from minutes against real five-man units. The rule was fixed
   * before the run; `note` carries the finding that the gap is the size of simulation noise.
   */
  lineupCheck: {
    verdict: "sampled_ok" | "sampled_worse";
    difference: number;
    z: number;
    n: number;
    note: string;
  };
}

/** units.json, loaded only by the simulator: real five-man units of the 30 unedited teams. */
export interface UnitsFile {
  season: string;
  teams: { teamId: number; players: number[]; o: UnitTable; d: UnitTable }[];
}
export interface UnitTable {
  /** Each five as positions in the team's `players` list. */
  fives: number[][];
  /** Possessions the five played on that side. */
  weights: number[];
}

export const ERA_STATS = [
  "pts", "fga", "fg3a", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf",
] as const;
export type EraStat = (typeof ERA_STATS)[number];

/** The order of every array of environment values. */
export const ERA_ENV = ["pace", "ortg", "fg3_pct", "fg3a_share"] as const;

/** eras/index.json. Season-indexed arrays follow `seasons`. */
export interface EraIndex {
  seasons: string[];
  eras: { id: number; first: string; last: string; label: string }[];
  models: Record<EraStat, EraModel>;
  /** League average per 36 minutes in each season. */
  means: Record<EraStat, number[]>;
  /** env[season] in ERA_ENV order: pace, points per 100 possessions, 3-point percentage and share of shots, as fractions. */
  env: number[][];
  /** Largest actual per-36 rate among players above 1,000 minutes, the group of the Phase 5 finding. */
  actualMax: Record<EraStat, (number | null)[]>;
  /**
   * For 3-point percentage only: the Phase 5 season distance[s][t] (simnba.era_translate.era_distance),
   * symmetric with zero diagonal, and skill drift. It is not the regression's league distance that
   * EraModel.variance.distance multiplies; the site computes that one from env, means, envSd and meanSd.
   */
  three: { intercept: (number | null)[]; drift: number; distance: number[][] };
}
/** The league-average regression of one stat (simnba.era_regression.EraRegression). */
export interface EraModel {
  shift: number;
  stretch: number;
  /** Coefficients of the standardised environment change, in ERA_ENV order. */
  env: number[];
  /** Coefficients of the environment change times the player's relative rate, in ERA_ENV order. */
  envRel: number[];
  /** Environment standard deviations, in ERA_ENV order. */
  envSd: number[];
  meanSd: number;
  intercept: number;
  slope: number;
  variance: { const: number; distance: number; invMinutes: number; pointSq: number };
  qLo: number;
  qHi: number;
}

/** eras/players.json: everyone the era machine knows, also players who have no rating. */
export interface EraPlayersFile {
  players: EraPlayer[];
}
export interface EraPlayer {
  id: number;
  name: string;
  /** Positions in EraIndex.seasons, ascending. */
  seasons: number[];
}

/** eras/<season>.json. Column arrays follow `ids`. */
export interface EraSeason {
  season: string;
  ids: number[];
  names: string[];
  /** Regular-season games with minutes, whole and at least 1; the player's own games that season. */
  games: number[];
  /** The season's minutes in total, over `games`, so minutes per game is gameMinutes / games. */
  gameMinutes: number[];
  /** Totals and the minutes they were recorded in; null where not recorded. */
  total: Partial<Record<EraStat, (number | null)[]>>;
  minutes: Partial<Record<EraStat, (number | null)[]>>;
  /** Shrunk 3-point skill: posterior median and 95% ends; null without attempts data. */
  three: ({ median: number; lo: number; hi: number; attempts: number } | null)[];
}

/** fit.json: the style terms. They lost their test; no other tool uses them. */
export interface FitFile {
  season: string;
  /** One set of roles; both sides use the same membership. */
  roles: string[];
  axes: { o: string[]; d: string[] };
  stats: FitStat[];
  teams: { teamId: number; o: number[]; d: number[] }[];
  /** Role membership probabilities in the latest season, one per role, summing to 1. */
  players: { playerId: number; season: string; teamId: number | null; roles: number[] }[];
}
export interface FitStat {
  stat: EraStat;
  side: "o" | "d";
  terms: { role: number; axis: number }[];
  beta: number[];
  /** draws[b][term] */
  draws: number[][];
}
