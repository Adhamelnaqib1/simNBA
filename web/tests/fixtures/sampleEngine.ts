/**
 * SAMPLE NUMBERS. Made-up answers for building and testing the look of the pages. They are not
 * model output, come from no formula in src/simnba, and make no claim to be right. Each answer
 * depends on its question only through a small hash of the state, so the numbers move when the
 * user changes something, and nothing else.
 *
 * The problems follow the rules the real engine checks (choices, players, minutes, seasons). This
 * file does not check everything the real engine will. Only the test pages under /parts/ use it;
 * a normal build must not contain it (tests/unit/results.test.ts).
 */
import { ERA_STATS, type EraStat, type Slot, type Tier } from "@/lib/data/types";
import { MAX_MINUTES, TEAM_MINUTES } from "@/lib/data/load";
import { abortError } from "@/lib/results/abort";
import type {
  ChangeAnswer,
  Engine,
  EraAnswer,
  Estimate,
  FitAnswer,
  Outcome,
  Problem,
  Ratings,
  Side,
  SimAnswer,
  TeamAnswer,
  TradeAnswer,
} from "@/lib/results/types";
import type {
  EraState,
  FitState,
  SimState,
  SwapState,
  TeamState,
  TradeState,
} from "@/lib/state/url";
import playersFile from "./data/players.json";
import teamsFile from "./data/teams.json";

/** Text the sample's error message carries, so a leaked build shows it. */
export const SAMPLE_NOTE = "Sample numbers, not model output (simnba-sample-8c41e2).";

/** The one fixed player the sample says has no data for the system fit. */
const NO_FIT_DATA_PLAYER = 108;
/** The one fixed player and season the sample says he did not play. */
const DID_NOT_PLAY_PLAYER = 1001;
const DID_NOT_PLAY_SEASON = "1995-96";
/** Games per simulated run: the fixture's sims count (sim.json). */
const GAMES = 2000;
const MARGIN_SD = 12;
const MARGIN_RANGE = 40;
const MINUTES_TOLERANCE = 0.05;
const MIN_PLAYERS = 5;
/** Two-sided 95% for the home win share's range (normal approximation). */
const Z95 = 1.96;

const PLAYERS = new Map(playersFile.players.map((p) => [p.id, p]));
const TEAMS = new Map(teamsFile.teams.map((t) => [t.id, t]));

export interface SampleOptions {
  /** Milliseconds each answer waits. The wait ends early if the question is dropped. */
  delayMs?: number;
  /** Reject each answer with an ordinary error instead of answering. */
  fail?: boolean;
}

const TIERS: Record<"roster" | "trade" | "fit" | "era" | "sim", Tier[]> = {
  roster: ["pbp", "rotation", "box"],
  trade: ["pbp", "rotation", "box"],
  fit: ["pbp", "shot zones"],
  era: ["box"],
  sim: ["pbp", "rotation"],
};

/** FNV-1a, 32 bits. Stable and small; the numbers only need to differ, not to be random. */
function hash(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** A number from 0 up to, not including, 1, for one named value of one question. */
function unitFor(question: string, salt: string): number {
  return hash(`${salt}|${question}`) / 2 ** 32;
}

function estimate(point: number, half: number): Estimate {
  return { point, lo: point - half, hi: point + half };
}

/** A player is rated when the data has his offence and defence; the rest count as unrated. */
function isRated(playerId: number): boolean {
  const player = PLAYERS.get(playerId);
  return player !== undefined && player.o !== null && player.d !== null;
}

function unratedOf(ids: readonly number[]): number[] {
  return [...new Set(ids)].filter((id) => !isRated(id));
}

/**
 * Offence and defence are drawn; net is their difference at the point, so the three agree. The
 * offence and defence halves add to the net's half of 7, giving the net a range 14 wide.
 */
function ratingsFor(question: string, salt: string): Ratings {
  const u = (name: string): number => unitFor(question, `${salt}.${name}`);
  const ortg = estimate(110 + 10 * u("ortg"), 3.5);
  const drtg = estimate(110 + 10 * u("drtg"), 3.5);
  return {
    net: estimate(ortg.point - drtg.point, 7),
    ortg,
    drtg,
  };
}

/** A change is the difference of the two points, so its sign always matches them. */
function changeOf(before: Ratings, after: Ratings): Ratings {
  return {
    net: estimate(after.net.point - before.net.point, 6),
    ortg: estimate(after.ortg.point - before.ortg.point, 6),
    drtg: estimate(after.drtg.point - before.drtg.point, 6),
  };
}

function changeAnswer(question: string, unrated: readonly number[]): ChangeAnswer {
  const before = ratingsFor(question, "before");
  const after = ratingsFor(question, "after");
  return { tiers: TIERS.roster, unrated, before, after, change: changeOf(before, after) };
}

function sideOf(side: Side | undefined): { side?: Side } {
  return side === undefined ? {} : { side };
}

/** Minutes outside 0 to the cap, NaN included. */
function minutesOutOfRange(minutes: number): boolean {
  return !(minutes >= 0 && minutes <= MAX_MINUTES);
}

/**
 * The first problem with a roster: a player listed twice, a player the data does not know, too
 * few players, minutes out of range, or minutes that do not add up to 240. Null when all is fine.
 */
function rosterProblem(slots: readonly Slot[], side?: Side): Problem | null {
  const ids = slots.map((slot) => slot.playerId);
  const repeated = ids.find((id, i) => ids.indexOf(id) !== i);
  if (repeated !== undefined) return { kind: "duplicate_player", playerId: repeated };
  const unknown = ids.find((id) => !PLAYERS.has(id));
  if (unknown !== undefined) return { kind: "unknown_player", playerId: unknown };
  if (slots.length < MIN_PLAYERS) {
    return { kind: "too_few_players", count: slots.length, ...sideOf(side) };
  }
  const bad = slots.find((slot) => minutesOutOfRange(slot.minutes));
  if (bad !== undefined) {
    return { kind: "minutes_player", playerId: bad.playerId, minutes: bad.minutes, ...sideOf(side) };
  }
  const total = slots.reduce((sum, slot) => sum + slot.minutes, 0);
  return Math.abs(total - TEAM_MINUTES) > MINUTES_TOLERANCE
    ? { kind: "minutes_total", total, ...sideOf(side) }
    : null;
}

function problemOr<T>(problem: Problem | null, value: () => T): Outcome<T> {
  return problem === null ? { ok: true, value: value() } : { ok: false, problem };
}

/** The answer, or `incomplete` while a choice the question needs is still missing. */
function incompleteIf<T>(missing: boolean, value: () => Outcome<T>): Outcome<T> {
  return missing ? { ok: false, problem: { kind: "incomplete" } } : value();
}

function teamAnswer(state: TeamState, question: string): TeamAnswer {
  const players = state.slots.map((slot) => ({
    playerId: slot.playerId,
    impact: isRated(slot.playerId)
      ? estimate(-3 + 6 * unitFor(question, `impact.${slot.playerId}`), 1.5)
      : null,
  }));
  return {
    tiers: TIERS.roster,
    ratings: ratingsFor(question, "team"),
    players,
    fiveUsage: fiveUsageOf(state.floor, question),
  };
}

/**
 * Usage of five and the signed effect of bringing it to 100%: above 100% the effect is a loss
 * (below 0), below 100% a gain (above 0). Null with fewer than five on the floor or an unknown usage.
 */
function fiveUsageOf(floor: readonly number[], question: string): TeamAnswer["fiveUsage"] {
  if (floor.length !== 5) return null;
  const known = floor.every((id) => PLAYERS.get(id)?.usg !== null && PLAYERS.has(id));
  if (!known) return null;
  const total = 0.9 + 0.2 * unitFor(question, "usage.total");
  return { total, effect: (1 - total) * 50 };
}

/** The trade's roster for one team after it: its roster, minus those sent out, plus those in. */
function rosterAfter(teamId: number, out: readonly number[], incoming: readonly number[]): Slot[] {
  const team = TEAMS.get(teamId);
  const kept = (team?.roster ?? []).filter((slot) => !out.includes(slot.playerId));
  return [...kept, ...incoming.map((playerId) => ({ playerId, minutes: 0 }))];
}

function tradeProblem(state: TradeState): Problem | null {
  const repeated = state.aOut.find((id) => state.bOut.includes(id));
  if (repeated !== undefined) return { kind: "duplicate_player", playerId: repeated };
  for (const slot of state.minutes) {
    if (!minutesOutOfRange(slot.minutes)) continue;
    // A player sent out by b joins a, and the other way round.
    const side: Side | undefined = state.bOut.includes(slot.playerId)
      ? "a"
      : state.aOut.includes(slot.playerId)
        ? "b"
        : undefined;
    return {
      kind: "minutes_player",
      playerId: slot.playerId,
      minutes: slot.minutes,
      ...sideOf(side),
    };
  }
  const a = rosterAfter(state.a ?? 0, state.aOut, state.bOut);
  if (a.length < MIN_PLAYERS) return { kind: "too_few_players", count: a.length, side: "a" };
  const b = rosterAfter(state.b ?? 0, state.bOut, state.aOut);
  if (b.length < MIN_PLAYERS) return { kind: "too_few_players", count: b.length, side: "b" };
  return null;
}

function tradeAnswer(state: TradeState, question: string): TradeAnswer {
  const unrated = unratedOf([...state.aOut, ...state.bOut]);
  return {
    a: changeAnswer(`${question}|a`, unrated),
    b: changeAnswer(`${question}|b`, unrated),
  };
}

function fitAnswer(question: string): FitAnswer {
  const stats = ERA_STATS.flatMap((stat) =>
    (["o", "d"] as const).map((side) => ({
      stat,
      side,
      factor: estimate(0.9 + 0.2 * unitFor(question, `${stat}.${side}`), 0.05),
    })),
  );
  return { tiers: TIERS.fit, stats };
}

/** The season the fixed player did not play, as the start or the target of the move. */
function eraProblem(state: EraState): Problem | null {
  if (state.player !== DID_NOT_PLAY_PLAYER) return null;
  for (const season of [state.from, state.to]) {
    if (season === DID_NOT_PLAY_SEASON) {
      return { kind: "did_not_play", playerId: DID_NOT_PLAY_PLAYER, season };
    }
  }
  return null;
}

function eraAnswer(state: EraState, question: string): EraAnswer {
  const stats: (EraStat | "fg3_pct")[] = [...ERA_STATS, "fg3_pct"];
  const rows = stats.map((stat) => {
    const u = (name: string): number => unitFor(question, `${stat}.${name}`);
    const share = stat === "fg3_pct";
    // The sample's "stl" was not recorded in the start season, so it has no value either side.
    const then = stat === "stl" ? null : share ? 0.3 + 0.1 * u("then") : 1 + 24 * u("then");
    const translated =
      then === null || state.to === null
        ? null
        : estimate(then * (0.8 + 0.4 * u("translated")), share ? 0.03 : then * 0.15);
    return {
      stat,
      then,
      translated,
      aboveReal: translated !== null && u("above") < 0.2,
    };
  });
  return { tiers: TIERS.era, rows };
}

/**
 * Whole-game counts for each weight, adding up to `total`. Zero weights get no game. The largest
 * fractional parts get the games left over (the earlier margin first on a tie).
 */
function wholeGames(weights: readonly number[], total: number): number[] {
  const sum = weights.reduce((acc, w) => acc + w, 0);
  const exact = weights.map((w) => (total * w) / sum);
  const counts = exact.map((x) => Math.floor(x));
  let missing = total - counts.reduce((acc, n) => acc + n, 0);
  const byRest = exact
    .map((x, i) => ({ i, rest: x - Math.floor(x), weight: weights[i] ?? 0 }))
    .filter(({ weight }) => weight > 0)
    .sort((a, b) => b.rest - a.rest || a.i - b.i);
  for (const { i } of byRest) {
    if (missing <= 0) break;
    counts[i] = (counts[i] ?? 0) + 1;
    missing -= 1;
  }
  return counts;
}

/** The smallest margin by which the games up to it reach `share` of all games. */
function quantile(margins: readonly { margin: number; games: number }[], share: number): number {
  let seen = 0;
  for (const { margin, games } of margins) {
    seen += games;
    if (seen >= share * GAMES) return margin;
  }
  return margins[margins.length - 1]?.margin ?? 0;
}

function simAnswer(state: SimState, question: string): SimAnswer {
  const mu = -6 + 12 * unitFor(question, "margin.mu");
  const points: number[] = [];
  for (let m = -MARGIN_RANGE; m <= MARGIN_RANGE; m += 1) points.push(m);
  // A game level after the last overtime stands at margin 0 and gets no count in this list.
  const weights = points.map((m) =>
    m === 0 ? 0 : Math.exp(-((m - mu) ** 2) / (2 * MARGIN_SD ** 2)),
  );
  const counts = wholeGames(weights, GAMES);
  const margins = points.map((margin, i) => ({ margin, games: counts[i] ?? 0 }));
  const mean = margins.reduce((sum, m) => sum + m.margin * m.games, 0) / GAMES;
  const wonAtHome = margins.filter((m) => m.margin > 0).reduce((sum, m) => sum + m.games, 0);
  const share = wonAtHome / GAMES;
  const half = Z95 * Math.sqrt((share * (1 - share)) / GAMES);
  const side = (name: string): "real" | "sampled" =>
    unitFor(question, `lineups.${name}`) < 0.5 ? "real" : "sampled";
  return {
    tiers: TIERS.sim,
    homeWins: { point: share, lo: Math.max(0, share - half), hi: Math.min(1, share + half) },
    margin: {
      point: mean,
      lo: quantile(margins, 0.025),
      hi: quantile(margins, 0.975),
    },
    margins,
    games: GAMES,
    seed: state.seed,
    lineups: { home: side("home"), away: side("away") },
    unrated: unratedOf([...state.home.slots, ...state.away.slots].map((s) => s.playerId)),
  };
}

/** Waits `ms`, or rejects with an AbortError as soon as the signal aborts. */
function pause(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.reject(abortError());
  if (ms <= 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(abortError());
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * One question: waits, fails if asked to, then answers. The question's key is the tool and the
 * whole state, so the hash changes when any part of the state changes.
 */
function question<S, T>(
  options: SampleOptions,
  tool: string,
  build: (state: S, key: string) => Outcome<T>,
): (state: S, signal: AbortSignal) => Promise<Outcome<T>> {
  return async (state, signal) => {
    await pause(options.delayMs ?? 0, signal);
    if (options.fail === true) throw new Error(SAMPLE_NOTE);
    return build(state, `${tool}|${JSON.stringify(state)}`);
  };
}

/** The sample engine with the given delay or failure, for the loading and error states. */
export function sampleEngineWith(options: SampleOptions): Engine {
  return {
    team: question<TeamState, TeamAnswer>(options, "team", (s, key) =>
      incompleteIf(s.team === null, () => problemOr(rosterProblem(s.slots), () => teamAnswer(s, key))),
    ),
    swap: question<SwapState, ChangeAnswer>(options, "swap", (s, key) =>
      incompleteIf(s.team === null || s.out === null || s.in === null, () =>
        problemOr(rosterProblem(s.slots), () =>
          changeAnswer(key, unratedOf([s.out ?? 0, s.in ?? 0])),
        ),
      ),
    ),
    trade: question<TradeState, TradeAnswer>(options, "trade", (s, key) =>
      incompleteIf(s.a === null || s.b === null, () =>
        problemOr(tradeProblem(s), () => tradeAnswer(s, key)),
      ),
    ),
    fit: question<FitState, FitAnswer>(options, "fit", (s, key) =>
      incompleteIf(s.player === null, () =>
        s.player === NO_FIT_DATA_PLAYER
          ? { ok: false, problem: { kind: "no_player_data", playerId: NO_FIT_DATA_PLAYER } }
          : { ok: true, value: fitAnswer(key) },
      ),
    ),
    era: question<EraState, EraAnswer>(options, "era", (s, key) =>
      incompleteIf(s.player === null || s.from === null || s.to === null, () =>
        problemOr(eraProblem(s), () => eraAnswer(s, key)),
      ),
    ),
    simulate: question<SimState, SimAnswer>(options, "simulate", (s, key) =>
      incompleteIf(s.home.team === null || s.away.team === null, () =>
        problemOr(
          rosterProblem(s.home.slots, "home") ?? rosterProblem(s.away.slots, "away"),
          () => simAnswer(s, key),
        ),
      ),
    ),
  };
}

/** The sample engine with no delay and no failure. */
export const sampleEngine: Engine = sampleEngineWith({});
