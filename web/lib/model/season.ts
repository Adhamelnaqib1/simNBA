/**
 * The season simulator: the wins of every team over a schedule, from team net ratings. Port of
 * `simulate_seasons` in src/simnba/season_sim.py (plan S1).
 *
 * Each simulated season takes one rating draw, the same row for every team, adds one season-long
 * miss per team, and plays every scheduled game with the Phase 4 margin model:
 * margin = (net home - net away) * n / 100 + hca + N(0, sigma^2), where n is the possessions of
 * the game. Home wins when the margin is above zero. Nothing here is fitted or hand-set: the
 * caller passes hca, sigma and the miss from seasons/index.json.
 *
 * Random numbers come from four seeded streams, so the draws, the misses, the game noise and the
 * conference tie-breaks never share one another's sequence. The numbers cannot equal numpy's; the
 * site only has to agree with the Python run within Monte Carlo error.
 */
import { normalCdf } from "./normal";
import { type Rng, createRng } from "./rng";

/** The inputs of one run. Every array is typed, so the run can be sent to a worker as it is. */
export interface SeasonInput {
  /**
   * Net rating of every team in every rating draw: draws * teams values, row by row, so draw b of
   * team t is at b * teams + t. Net is points per 100 possessions.
   */
  readonly net: Float64Array;
  readonly teams: number;
  /** Standard deviation of the season-long miss of a team's net rating. */
  readonly missSd: number;
  /** Pace of every team: possessions per game. */
  readonly pace: Float64Array;
  /** The regular-season games as home and away positions, flat: game g is at 2g and 2g + 1. */
  readonly schedule: Int32Array;
  readonly hca: number;
  readonly sigma: number;
  readonly sims: number;
  readonly seed: number;
  /** Conference of every team, 0 or 1. A place is worked out inside the watched team's conference. */
  readonly conf: Uint8Array;
  /** The team whose place in its conference is reported. */
  readonly watch: number;
}

/** The outputs of one run. */
export interface SeasonOutput {
  /** Wins of every team in every season: sims * teams values, season s and team t at s * teams + t. */
  readonly wins: Int32Array;
  /** The watched team's place in its conference in each season, 1 for first. */
  readonly place: Uint8Array;
}

const STREAM_DRAWS = 0;
const STREAM_MISSES = 1;
const STREAM_GAMES = 2;
const STREAM_TIES = 3;

/**
 * The possessions of one game: the mean of the two paces, rounded half up. The same rule as
 * phase4.n_possessions in Python, which the simulator's margin is scaled by.
 */
export function possessionCount(paceHome: number, paceAway: number): number {
  return Math.floor((paceHome + paceAway) / 2 + 0.5);
}

/**
 * The chance that the home team wins one game: Phi(((net home - net away) * n / 100 + hca) / sigma),
 * the margin model of the module comment with its noise integrated out.
 */
export function gameWinChance(
  netHome: number,
  netAway: number,
  n: number,
  hca: number,
  sigma: number,
): number {
  return normalCdf(((netHome - netAway) * (n / 100) + hca) / sigma);
}

/**
 * Standard normal draws by the Box-Muller transform. Each uniform pair gives two normals; the
 * second is kept for the next call, so the stream uses one uniform per normal on average.
 */
function gaussian(rng: Rng): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const value = spare;
      spare = null;
      return value;
    }
    const u = 1 - rng.next(); // in (0, 1], so the logarithm is finite
    const v = rng.next();
    const radius = Math.sqrt(-2 * Math.log(u));
    const angle = 2 * Math.PI * v;
    spare = radius * Math.sin(angle);
    return radius * Math.cos(angle);
  };
}

/** Refuses an input whose shapes, values or positions do not fit together. */
function checkInput(input: SeasonInput): number {
  const { teams, sims, net, pace, schedule, conf, watch } = input;
  if (!Number.isInteger(teams) || teams < 2) throw new RangeError(`teams must be at least 2, got ${teams}`);
  if (net.length === 0 || net.length % teams !== 0) {
    throw new RangeError(`net must hold whole draws of ${teams} teams, got ${net.length} values`);
  }
  if (!Array.from(net).every(Number.isFinite)) throw new RangeError("net must be finite");
  if (pace.length !== teams || !Array.from(pace).every((p) => Number.isFinite(p) && p > 0)) {
    throw new RangeError(`pace must be one positive value per team (${teams})`);
  }
  if (schedule.length === 0 || schedule.length % 2 !== 0) {
    throw new RangeError("schedule must hold home and away positions in pairs");
  }
  for (let g = 0; g < schedule.length / 2; g += 1) {
    const home = schedule[2 * g] ?? -1;
    const away = schedule[2 * g + 1] ?? -1;
    if (home < 0 || home >= teams || away < 0 || away >= teams) {
      throw new RangeError(`game ${g} has a team outside the ${teams} teams`);
    }
    if (home === away) throw new RangeError(`game ${g} has one team on both sides`);
  }
  if (!Number.isFinite(input.missSd) || input.missSd < 0) throw new RangeError("missSd must be 0 or more");
  if (!Number.isFinite(input.hca)) throw new RangeError("hca must be finite");
  if (!Number.isFinite(input.sigma) || input.sigma <= 0) throw new RangeError("sigma must be positive");
  if (!Number.isInteger(sims) || sims < 1) throw new RangeError(`sims must be at least 1, got ${sims}`);
  if (conf.length !== teams || !Array.from(conf).every((c) => c === 0 || c === 1)) {
    throw new RangeError(`conf must be 0 or 1 for each of the ${teams} teams`);
  }
  if (!Number.isInteger(watch) || watch < 0 || watch >= teams) {
    throw new RangeError(`watch must be a team position from 0 to ${teams - 1}`);
  }
  return net.length / teams;
}

/**
 * The watched team's place in its conference in one season. Teams with more wins come first; a
 * tie goes to the team with the lower random key, so ties are broken at random with the seed.
 */
function placeOf(wins: Int32Array, offset: number, input: SeasonInput, keys: Float64Array, ties: Rng): number {
  for (let t = 0; t < input.teams; t += 1) keys[t] = ties.next();
  const { conf, watch, teams } = input;
  const own = wins[offset + watch] ?? 0;
  const ownKey = keys[watch] ?? 0;
  let place = 1;
  for (let t = 0; t < teams; t += 1) {
    if (t === watch || conf[t] !== conf[watch]) continue;
    const theirs = wins[offset + t] ?? 0;
    if (theirs > own || (theirs === own && (keys[t] ?? 0) < ownKey)) place += 1;
  }
  return place;
}

/**
 * Wins of every team in every simulated season, and the watched team's conference place. The same
 * inputs and seed always give the same output.
 */
export function simulateSeason(input: SeasonInput): SeasonOutput {
  const draws = checkInput(input);
  const { teams, sims, net, pace, schedule, hca, sigma, missSd, seed } = input;
  const games = schedule.length / 2;
  // Each game's scale is its possessions over 100, so its margin is the net difference times it.
  const scale = new Float64Array(games);
  for (let g = 0; g < games; g += 1) {
    const home = schedule[2 * g] ?? 0;
    const away = schedule[2 * g + 1] ?? 0;
    scale[g] = possessionCount(pace[home] ?? 0, pace[away] ?? 0) / 100;
  }
  const pick = createRng(seed, STREAM_DRAWS);
  const miss = gaussian(createRng(seed, STREAM_MISSES));
  const noise = gaussian(createRng(seed, STREAM_GAMES));
  const ties = createRng(seed, STREAM_TIES);
  const wins = new Int32Array(sims * teams);
  const place = new Uint8Array(sims);
  const season = new Float64Array(teams);
  const keys = new Float64Array(teams);
  for (let s = 0; s < sims; s += 1) {
    const row = Math.floor(pick.next() * draws) * teams;
    for (let t = 0; t < teams; t += 1) season[t] = (net[row + t] ?? 0) + missSd * miss();
    const offset = s * teams;
    for (let g = 0; g < games; g += 1) {
      const home = schedule[2 * g] ?? 0;
      const away = schedule[2 * g + 1] ?? 0;
      const margin = ((season[home] ?? 0) - (season[away] ?? 0)) * (scale[g] ?? 0) + hca + sigma * noise();
      const winner = margin > 0 ? home : away;
      wins[offset + winner] = (wins[offset + winner] ?? 0) + 1;
    }
    place[s] = placeOf(wins, offset, input, keys, ties);
  }
  return { wins, place };
}
