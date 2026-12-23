import type { Slot, SimFile, UnitTable, UsageCurve } from "@/lib/data/types";
import type { Estimate, SimAnswer } from "@/lib/results/types";
import { createRng, type Rng } from "./rng";

/**
 * Possession-level game simulator, ported from `src/simnba/simulator.py` (`simulate_games`,
 * `tilt`, `_PointsTable`). Python is the truth: the formulas are kept as they are.
 *
 * Pure: no IO, no Date, no Math.random. Randomness comes from the seeded generator in ./rng.
 */

/** A points distribution over 0..MAX_POINTS points on one possession. */
export type Pi = readonly [number, number, number, number, number];

/** A possession scores 0..4 points (an and-one three, rarely a four-point play). */
export const MAX_POINTS = 4;
/** Mu grid for the tilted-CDF table: spacing about 1e-3, interpolation error about 1e-7. */
export const N_GRID = 4001;
/** The grid stops this far inside the open mu range; mu beyond it is clipped. */
export const GRID_MARGIN = 1e-3;
/** Bisection bracket for the tilt parameter, far beyond any reachable mean. */
const THETA_BOUND = 200;
/** 100 halvings resolve theta far below float precision. */
const BISECT_STEPS = 100;
/** Tolerance on sum(pi) = 1, as in the Python source. */
const PI_SUM_TOL = 1e-9;

/** Checks pi is five finite non-negative shares summing to 1; throws RangeError otherwise. */
export function checkPi(pi: readonly number[]): void {
  if (pi.length !== MAX_POINTS + 1) {
    throw new RangeError(`pi must have length ${MAX_POINTS + 1}, got ${pi.length}`);
  }
  if (pi.some((p) => !Number.isFinite(p) || p < 0)) {
    throw new RangeError("pi must be finite and non-negative");
  }
  const total = pi.reduce((a, b) => a + b, 0);
  if (Math.abs(total - 1) > PI_SUM_TOL) {
    throw new RangeError(`pi must sum to 1, got ${total}`);
  }
}

/** The tilted distribution p_k proportional to pi_k exp(theta k), computed stably in log space. */
function tiltedRow(logPi: readonly number[], theta: number): number[] {
  const logw = logPi.map((lp, k) => lp + theta * k);
  const top = Math.max(...logw);
  const w = logw.map((x) => Math.exp(x - top));
  const total = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / total);
}

function meanOf(p: readonly number[]): number {
  return p.reduce((acc, prob, k) => acc + k * prob, 0);
}

/**
 * Exponential tilt p_k proportional to pi_k exp(theta k), with sum_k k p_k = mu.
 *
 * The tilted mean rises with theta, so theta is found by bisection on [-200, 200]. theta = 0
 * when mu is the mean of pi. mu must lie in the open interval between the lowest and the highest
 * outcome with positive mass; otherwise the function throws RangeError.
 */
export function tilt(pi: readonly number[], mu: number): number[] {
  checkPi(pi);
  const support = pi.flatMap((p, k) => (p > 0 ? [k] : []));
  if (support.length < 2) throw new RangeError("pi needs at least two outcomes with positive mass");
  const loK = support[0] ?? 0;
  const hiK = support[support.length - 1] ?? MAX_POINTS;
  if (!(mu > loK && mu < hiK)) {
    throw new RangeError(`mu must lie in the open interval (${loK}, ${hiK}), got ${mu}`);
  }
  const logPi = pi.map((p) => Math.log(p));
  let lo = -THETA_BOUND;
  let hi = THETA_BOUND;
  for (let step = 0; step < BISECT_STEPS; step += 1) {
    const mid = 0.5 * (lo + hi);
    if (meanOf(tiltedRow(logPi, mid)) < mu) lo = mid;
    else hi = mid;
  }
  return tiltedRow(logPi, 0.5 * (lo + hi));
}

// ---------------------------------------------------------------- sampled fives

/** Five players are on the floor at any moment. */
const ON_COURT = 5;
/** Shares must sum to 5 within float noise only. */
const SHARE_SUM_TOL = 1e-9;
/** Slack for one interval fitting one point spacing (float noise). */
const LENGTH_TOL = 1e-12;
/** Keeps u + 4 below 5 in floating point, so every point lands in the roster. */
const U_MAX = 1 - 2 ** -40;
/** Lineup draws per side, as N_LINEUPS in app_lineups.py. */
export const SAMPLED_FIVES = 20_000;

/** One five-man unit: sorted player ids and how many possessions it was drawn for. */
export interface Lineup {
  readonly players: readonly number[];
  readonly weight: number;
}

/** One team's input for the simulator. `units` is null for a team whose roster was changed. */
export interface SimSide {
  readonly slots: readonly Slot[];
  readonly pace: number;
  readonly units: { o: UnitTable; d: UnitTable; players: readonly number[] } | null;
}

/** Whether a side's fives are drawn from its minutes or taken from its real units. */
export type FivesSource = "real" | "sampled";

function checkShares(shares: readonly number[]): void {
  if (shares.some((s) => !Number.isFinite(s) || s < 0 || s > 1)) {
    throw new RangeError("every share must be finite and lie in [0, 1]");
  }
  const positive = shares.filter((s) => s > 0).length;
  if (positive < ON_COURT) {
    throw new RangeError(`need at least ${ON_COURT} players with a positive share, got ${positive}`);
  }
  const total = shares.reduce((a, b) => a + b, 0);
  if (Math.abs(total - ON_COURT) > SHARE_SUM_TOL) {
    throw new RangeError(`shares must sum to ${ON_COURT}, got ${total}`);
  }
}

/** Fisher-Yates shuffle of 0..m-1: a fresh uniform order. */
function shuffledOrder(m: number, rng: Rng): number[] {
  const order = Array.from({ length: m }, (_, i) => i);
  for (let i = m - 1; i > 0; i -= 1) {
    const j = Math.floor(rng.next() * (i + 1));
    [order[i], order[j]] = [order[j] ?? 0, order[i] ?? 0];
  }
  return order;
}

/**
 * Draws `n` five-man units from on-court shares by systematic sampling.
 *
 * Each row shuffles the roster afresh, lays the players end to end on [0, 5) with lengths equal
 * to their shares, and picks the player under each of the points u, u+1, ..., u+4 for one uniform
 * u. Player i is in a row with probability exactly s_i, and a share of 1 is always in. Returns
 * positions into `shares` (not player ids), ascending within each row.
 */
export function sampleFives(shares: readonly number[], n: number, rng: Rng): number[][] {
  checkShares(shares);
  if (!Number.isInteger(n) || n < 1) throw new RangeError(`n must be a positive integer, got ${n}`);
  const m = shares.length;
  const gap = ON_COURT - shares.reduce((a, b) => a + b, 0);
  // The float gap goes to the smallest positive share, from its position onward, so the
  // intervals still cover [0, 5) exactly and that share's interval stays one point spacing long.
  let star = -1;
  for (let i = 0; i < m; i += 1) {
    const s = shares[i] ?? 0;
    if (s > 0 && (star < 0 || s < (shares[star] ?? 0))) star = i;
  }
  if ((shares[star] ?? 0) + gap > 1 + LENGTH_TOL) {
    throw new RangeError("the rounding gap cannot be absorbed: every positive share is near 1");
  }
  const rows: number[][] = [];
  for (let r = 0; r < n; r += 1) {
    const order = shuffledOrder(m, rng);
    const posStar = order.indexOf(star);
    const cum: number[] = [];
    let acc = 0;
    for (let j = 0; j < m; j += 1) {
      acc += shares[order[j] ?? 0] ?? 0;
      const withGap = acc + (j >= posStar ? gap : 0);
      cum.push(j === 0 ? withGap : Math.max(withGap, cum[j - 1] ?? withGap));
    }
    let lastPositive = m - 1;
    while (lastPositive > 0 && (shares[order[lastPositive] ?? 0] ?? 0) === 0) lastPositive -= 1;
    const u = Math.min(rng.next(), U_MAX);
    const five: number[] = [];
    for (let k = 0; k < ON_COURT; k += 1) {
      const point = u + k;
      let slot = 0;
      while (slot < m && (cum[slot] ?? Infinity) <= point) slot += 1;
      // A point past the last bound (float rounding at the top of [0, 5)) goes to the last
      // player with a positive share, never to a zero-share player.
      five.push(order[Math.min(slot, lastPositive)] ?? 0);
    }
    five.sort((a, b) => a - b);
    if (new Set(five).size !== ON_COURT) {
      throw new RangeError("sampled five repeats a player: the shares are too noisy");
    }
    rows.push(five);
  }
  return rows;
}

/**
 * Five-man units drawn from minutes (s_i = minutes / regulation minutes), aggregated to one row
 * per distinct five with its draw count as the weight. The weights add up to `n`.
 */
export function sampleLineups(
  slots: readonly Slot[],
  regulationMinutes: number,
  n: number,
  rng: Rng,
): Lineup[] {
  if (!Number.isFinite(regulationMinutes) || regulationMinutes <= 0) {
    throw new RangeError(`regulation minutes must be positive, got ${regulationMinutes}`);
  }
  if (new Set(slots.map((s) => s.playerId)).size !== slots.length) {
    throw new RangeError("a player appears twice in the roster");
  }
  const shares = slots.map((s) => s.minutes / regulationMinutes);
  const positions = sampleFives(shares, n, rng);
  const counts = new Map<string, Lineup>();
  for (const row of positions) {
    const players = row.map((pos) => {
      const slot = slots[pos];
      if (slot === undefined) throw new RangeError(`sampled position ${pos} is outside the roster`);
      return slot.playerId;
    });
    const key = players.join(",");
    const seen = counts.get(key);
    counts.set(key, { players, weight: (seen?.weight ?? 0) + 1 });
  }
  return [...counts.values()];
}

/**
 * Decides where a side's fives come from. A changed team (no real units) is always sampled from
 * its minutes. An unchanged real team uses its real units unless the held-out check found the
 * sampled lineups at least as good ("sampled_ok"), in which case it is sampled too.
 */
export function fivesSource(side: SimSide, check: SimFile["lineupCheck"]): FivesSource {
  if (side.units === null) return "sampled";
  return check.verdict === "sampled_ok" ? "sampled" : "real";
}

// ---------------------------------------------------------------- points and the game

/** 95% two-sided normal quantile, for the Wilson interval (the Python source uses 1.96 too). */
const Z_95 = 1.96;
/** The 2.5 and 97.5 percentiles of the margins. */
const MARGIN_LO = 2.5;
const MARGIN_HI = 97.5;

/** Tilted CDFs on a mu grid for inverse-CDF sampling of possession points. */
interface PointsTable {
  readonly muMin: number;
  readonly step: number;
  /** Row i holds P(< 1), P(< 2), P(< 3), P(< 4) at grid point i, row-major (N_GRID x 4). */
  readonly cdf: Float64Array;
}

/** Tables already built, by pi. The grid costs about 4000 tilts, and a run repeats the same pi. */
const pointsTables = new Map<string, PointsTable>();

function pointsTable(pi: Pi): PointsTable {
  const key = pi.join(",");
  const cached = pointsTables.get(key);
  if (cached !== undefined) return cached;
  const table = buildPointsTable(pi);
  pointsTables.set(key, table);
  return table;
}

function buildPointsTable(pi: Pi): PointsTable {
  const support = pi.flatMap((p, k) => (p > 0 ? [k] : []));
  const first = (support[0] ?? 0) + GRID_MARGIN;
  const last = (support[support.length - 1] ?? MAX_POINTS) - GRID_MARGIN;
  const step = (last - first) / (N_GRID - 1);
  const cdf = new Float64Array(N_GRID * MAX_POINTS);
  for (let i = 0; i < N_GRID; i += 1) {
    const p = tilt(pi, first + i * step);
    let acc = 0;
    for (let k = 0; k < MAX_POINTS; k += 1) {
      acc += p[k] ?? 0;
      cdf[i * MAX_POINTS + k] = acc;
    }
  }
  return { muMin: first, step, cdf };
}

/** Index of the first cumulative weight above u (searchsorted side="right"), clamped to the last. */
function pickIndex(cum: Float64Array, u: number): number {
  let lo = 0;
  let hi = cum.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if ((cum[mid] ?? Infinity) <= u) lo = mid + 1;
    else hi = mid;
  }
  return Math.min(lo, cum.length - 1);
}

/** P(fewer than k + 1 points) at mean `mu`, linearly interpolated between grid rows. */
function cdfAt(table: PointsTable, mu: number, k: number): number {
  const clipped = Math.min(Math.max(mu, table.muMin), table.muMin + table.step * (N_GRID - 1));
  const x = (clipped - table.muMin) / table.step;
  const i = Math.min(Math.floor(x), N_GRID - 2);
  const w = x - i;
  return (
    (table.cdf[i * MAX_POINTS + k] ?? 0) * (1 - w) +
    (table.cdf[(i + 1) * MAX_POINTS + k] ?? 0) * w
  );
}

/** The interpolated CDF of points at mean `mu` for the distribution `pi`: P(< 1) .. P(< 4). */
export function pointsCdf(pi: Pi, mu: number): number[] {
  const table = pointsTable(pi);
  return Array.from({ length: MAX_POINTS }, (_, k) => cdfAt(table, mu, k));
}

/** Points on one possession with mean `mu` (in points): u counts the CDF levels it clears. */
function possessionPoints(table: PointsTable, mu: number, u: number): number {
  let points = 0;
  for (let k = 0; k < MAX_POINTS; k += 1) {
    if (u >= cdfAt(table, mu, k)) points += 1;
  }
  return points;
}

/** Wilson score interval for a share of wins (half wins count half), at 95%. */
export function wilsonInterval(share: number, games: number): Estimate {
  const z2 = Z_95 * Z_95;
  const denominator = 1 + z2 / games;
  const centre = (share + z2 / (2 * games)) / denominator;
  const half =
    (Z_95 * Math.sqrt((share * (1 - share)) / games + z2 / (4 * games * games))) / denominator;
  return { point: share, lo: Math.max(0, centre - half), hi: Math.min(1, centre + half) };
}

/**
 * Possessions each team plays in regulation, and in each overtime. Regulation is the mean of the
 * two paces, rounded half up; overtime scales that by the overtime length and is at least one.
 */
export function possessionCounts(
  paceHome: number,
  paceAway: number,
  regulationMinutes: number,
  overtimeMinutes: number,
): { regulation: number; overtime: number } {
  const regulation = roundHalfUp((paceHome + paceAway) / 2);
  const overtime = Math.max(1, roundHalfUp((regulation * overtimeMinutes) / regulationMinutes));
  return { regulation, overtime };
}

/** Numpy's default (linear) percentile of an ascending array. */
export function percentile(sorted: ArrayLike<number>, q: number): number {
  const pos = ((sorted.length - 1) * q) / 100;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, sorted.length - 1);
  const below = sorted[lo] ?? NaN;
  return below + (pos - lo) * ((sorted[hi] ?? NaN) - below);
}

/** Rounds half up as Python's `_round_half_up`. */
function roundHalfUp(x: number): number {
  return Math.floor(x + 0.5);
}

// ---------------------------------------------------------------- the simulator

/**
 * One match-up's inputs. `ratings.o[k][b]` and `ratings.d[k][b]` are player column k's offence
 * and defence rating in RAPM draw b, already shrunk (never shrink again). `column` maps a player
 * id to k; a player without a column is unrated and counts as 0.
 */
export interface SimInput {
  readonly home: SimSide;
  readonly away: SimSide;
  readonly ratings: {
    readonly o: readonly Float64Array[];
    readonly d: readonly Float64Array[];
    readonly column: ReadonlyMap<number, number>;
  };
  readonly league: { level: number; home: number };
  readonly sim: SimFile;
  /** Usage and shot share by player id; null is a missing share, and a player absent is missing. */
  readonly usage: ReadonlyMap<number, { usg: number | null; shot: number | null }>;
  readonly curve: UsageCurve;
  readonly seed: number;
  /** Games to simulate; defaults to `sim.sims`. */
  readonly games?: number;
}

/** A team's lineups in sampling form: cumulative weights, RAPM sums per draw, usage adjustment. */
interface SideTable {
  readonly count: number;
  readonly cum: Float64Array;
  /** Row b holds the five-man sums of draw b, row-major (draws x count). */
  readonly sums: Float64Array;
  /** U(L) per lineup for offence rows; zero for defence rows. */
  readonly uAdj: Float64Array;
}

interface TeamTables {
  readonly offence: SideTable;
  readonly defence: SideTable;
}

interface Match {
  readonly home: TeamTables;
  readonly away: TeamTables;
  readonly points: PointsTable;
  readonly level: number;
  readonly homeTerm: number;
  readonly homeStream: Rng;
  readonly awayStream: Rng;
  readonly gameStream: Rng;
}

type Output = Omit<SimAnswer, "tiers" | "unrated">;

function checkPositive(name: string, value: number): void {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(`${name} must be positive and finite, got ${value}`);
  }
}

/** Checks the input at the boundary and returns the number of RAPM draws. */
function validateInput(input: SimInput, games: number): number {
  if (!Number.isInteger(games) || games < 1) {
    throw new RangeError(`games must be a positive integer, got ${games}`);
  }
  checkPi(input.sim.pi);
  checkPositive("regulation minutes", input.sim.regulationMinutes);
  checkPositive("overtime minutes", input.sim.overtimeMinutes);
  if (!Number.isInteger(input.sim.maxOvertimes) || input.sim.maxOvertimes < 0) {
    throw new RangeError(`maxOvertimes must be a non-negative integer, got ${input.sim.maxOvertimes}`);
  }
  for (const [name, value] of [
    ["level", input.league.level],
    ["home", input.league.home],
  ] as const) {
    if (!Number.isFinite(value)) throw new RangeError(`${name} must be finite, got ${value}`);
  }
  checkPositive("home pace", input.home.pace);
  checkPositive("away pace", input.away.pace);

  const { o, d, column } = input.ratings;
  const draws = o[0]?.length ?? 0;
  if (o.length === 0 || o.length !== d.length || draws < 1) {
    throw new RangeError("ratings need one offence and one defence array per player column");
  }
  for (const [name, arrays] of [
    ["offence", o],
    ["defence", d],
  ] as const) {
    for (const row of arrays) {
      if (row.length !== draws) {
        throw new RangeError(`every ${name} rating array must hold one value per draw`);
      }
      // A NaN would pass through the sums as a missing point and print a result; refuse it.
      if (row.some((value) => !Number.isFinite(value))) {
        throw new RangeError(`${name} ratings must be finite in every draw`);
      }
    }
  }
  for (const [pid, col] of column) {
    if (!Number.isInteger(col) || col < 0 || col >= o.length) {
      throw new RangeError(`player ${pid} has column ${col} outside the ratings`);
    }
  }
  return draws;
}

/** A real team's five-man units as sorted player ids, one row per unit. */
function unitLineups(table: UnitTable, players: readonly number[]): Lineup[] {
  if (table.fives.length !== table.weights.length) {
    throw new RangeError("units need one weight per five");
  }
  return table.fives.map((positions, i) => {
    const ids = positions.map((pos) => {
      const pid = players[pos];
      if (pid === undefined) throw new RangeError(`unit position ${pos} is not in the team's players`);
      return pid;
    });
    if (ids.length !== ON_COURT || new Set(ids).size !== ON_COURT) {
      throw new RangeError("a unit must hold five distinct players");
    }
    const weight = table.weights[i];
    if (weight === undefined) throw new RangeError("units need one weight per five");
    return { players: ids.sort((a, b) => a - b), weight };
  });
}

/** The lineups one side draws its possessions from, for offence ("o") or defence ("d"). */
function sideLineups(
  side: SimSide,
  source: FivesSource,
  which: "o" | "d",
  sim: SimFile,
  rng: Rng,
): Lineup[] {
  if (source === "sampled") {
    return sampleLineups(side.slots, sim.regulationMinutes, SAMPLED_FIVES, rng);
  }
  if (side.units === null) throw new RangeError("a team with no real units cannot use them");
  return unitLineups(side.units[which], side.units.players);
}

function buildTable(
  lineups: readonly Lineup[],
  draws: readonly Float64Array[],
  column: ReadonlyMap<number, number>,
  uAdjust: ((five: readonly number[]) => number) | null,
): SideTable {
  const total = lineups.reduce((acc, l) => acc + l.weight, 0);
  if (lineups.some((l) => !Number.isFinite(l.weight) || l.weight < 0) || !(total > 0)) {
    throw new RangeError("a team has no lineup weight for this season and side");
  }
  const count = lineups.length;
  const cum = new Float64Array(count);
  let acc = 0;
  lineups.forEach((l, i) => {
    acc += l.weight / total;
    cum[i] = acc;
  });
  const draw = draws[0]?.length ?? 0;
  const sums = new Float64Array(draw * count);
  const uAdj = new Float64Array(count);
  lineups.forEach((l, i) => {
    // An unrated player adds nothing: the caller lists him as unrated.
    const cols = l.players.map((pid) => column.get(pid));
    for (let b = 0; b < draw; b += 1) {
      let s = 0;
      for (const col of cols) if (col !== undefined) s += draws[col]?.[b] ?? 0;
      sums[b * count + i] = s;
    }
    if (uAdjust !== null) {
      const value = uAdjust(l.players);
      if (!Number.isFinite(value)) throw new RangeError("usage adjustment must be finite");
      uAdj[i] = value;
    }
  });
  return { count, cum, sums, uAdj };
}

function teamTables(
  side: SimSide,
  source: FivesSource,
  rng: Rng,
  input: SimInput,
  uAdjust: (five: readonly number[]) => number,
): TeamTables {
  const offence = sideLineups(side, source, "o", input.sim, rng);
  const defence = sideLineups(side, source, "d", input.sim, rng);
  return {
    offence: buildTable(offence, input.ratings.o, input.ratings.column, uAdjust),
    defence: buildTable(defence, input.ratings.d, input.ratings.column, null),
  };
}

/** One possession: a lineup from each side's stream, then points from the tilted CDF. */
function possession(
  match: Match,
  off: SideTable,
  def: SideTable,
  base: number,
  draw: number,
  offStream: Rng,
  defStream: Rng,
): number {
  const o = pickIndex(off.cum, offStream.next());
  const d = pickIndex(def.cum, defStream.next());
  const mu =
    (base + (off.sums[draw * off.count + o] ?? 0) - (def.sums[draw * def.count + d] ?? 0) +
      (off.uAdj[o] ?? 0)) /
    100;
  return possessionPoints(match.points, mu, match.gameStream.next());
}

/** Home points minus away points over `possessions` possessions each. */
function playGame(match: Match, draw: number, possessions: number): number {
  let margin = 0;
  for (let p = 0; p < possessions; p += 1) {
    const homePts = possession(
      match,
      match.home.offence,
      match.away.defence,
      match.level + match.homeTerm,
      draw,
      match.homeStream,
      match.awayStream,
    );
    const awayPts = possession(
      match,
      match.away.offence,
      match.home.defence,
      match.level,
      draw,
      match.awayStream,
      match.homeStream,
    );
    margin += homePts - awayPts;
  }
  return margin;
}

/** The margins of one match-up, reduced to the answer's fields. */
function summarise(
  margins: Float64Array,
  games: number,
  seed: number,
  lineups: Output["lineups"],
): Output {
  let homeWins = 0;
  let unresolved = 0;
  let total = 0;
  for (const m of margins) {
    total += m;
    if (m > 0) homeWins += 1;
    else if (m === 0) unresolved += 1;
  }
  const share = (homeWins + 0.5 * unresolved) / games;
  const sorted = Float64Array.from(margins).sort();
  const lowest = sorted[0] ?? 0;
  const highest = sorted[sorted.length - 1] ?? 0;
  const counts = new Map<number, number>();
  for (const m of sorted) counts.set(m, (counts.get(m) ?? 0) + 1);
  const histogram: { margin: number; games: number }[] = [];
  for (let value = lowest; value <= highest; value += 1) {
    histogram.push({ margin: value, games: counts.get(value) ?? 0 });
  }
  return {
    homeWins: wilsonInterval(share, games),
    margin: {
      point: total / games,
      lo: percentile(sorted, MARGIN_LO),
      hi: percentile(sorted, MARGIN_HI),
    },
    margins: histogram,
    games,
    seed,
    lineups,
  };
}

/**
 * Simulates `games` games of one match-up, possession by possession, and summarises them.
 *
 * Simulation i uses RAPM draw i mod B. Each team plays round((pace home + pace away) / 2)
 * possessions; a game still level plays round(n * overtime / regulation) more each, up to
 * `maxOvertimes` times, and one still level after them stands at 0 and counts half a win for
 * each side. Each team's own lineup draws come from its own stream, and points from a third
 * stream, so the streams of home lineups, away lineups and game outcomes stay separate.
 * `uAdjust` gives U(L) for an offence five (ids, any order).
 */
export function simulate(
  input: SimInput,
  uAdjust: (five: readonly number[]) => number,
): Output {
  const games = input.games ?? input.sim.sims;
  const draws = validateInput(input, games);
  const homeStream = createRng(input.seed, 0);
  const awayStream = createRng(input.seed, 1);
  const gameStream = createRng(input.seed, 2);
  const homeSource = fivesSource(input.home, input.sim.lineupCheck);
  const awaySource = fivesSource(input.away, input.sim.lineupCheck);
  const match: Match = {
    home: teamTables(input.home, homeSource, homeStream, input, uAdjust),
    away: teamTables(input.away, awaySource, awayStream, input, uAdjust),
    points: pointsTable(input.sim.pi),
    level: input.league.level,
    homeTerm: input.league.home,
    homeStream,
    awayStream,
    gameStream,
  };
  const { regulation: possessions, overtime } = possessionCounts(
    input.home.pace,
    input.away.pace,
    input.sim.regulationMinutes,
    input.sim.overtimeMinutes,
  );
  const margins = new Float64Array(games);
  for (let i = 0; i < games; i += 1) {
    const draw = i % draws;
    let margin = playGame(match, draw, possessions);
    for (let ot = 0; ot < input.sim.maxOvertimes && margin === 0; ot += 1) {
      margin += playGame(match, draw, overtime);
    }
    margins[i] = margin;
  }
  return summarise(margins, games, input.seed, { home: homeSource, away: awaySource });
}
