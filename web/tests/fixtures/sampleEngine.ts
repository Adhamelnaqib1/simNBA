/**
 * SAMPLE NUMBERS. Made-up answers for building and testing the look of the pages. They are not
 * model output, come from no formula in src/simnba, and make no claim to be right. Each answer
 * depends on its question only through a small hash of the state, so the numbers move when the
 * user changes something, and nothing else.
 *
 * The problems follow the rules the real engine checks (minutes, players, seasons). This file does
 * not check everything the real engine will. Only the test pages under /parts/ use it; a normal
 * build must not contain it (tests/unit/normalBuild.test.ts).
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

/** Text the sample's error message carries, so a leaked build shows it. */
export const SAMPLE_NOTE = "Sample numbers, not model output (simnba-sample-8c41e2).";

/** The season the sample says was not recorded. */
const NOT_RECORDED = "1995-96";
/** Games per simulated run: the fixture's sims count (sim.json). */
const GAMES = 2000;
const MARGIN_SD = 12;
const MARGIN_RANGE = 40;
const MINUTES_TOLERANCE = 0.05;
const MIN_PLAYERS = 5;

const PLAYERS = new Map(playersFile.players.map((p) => [p.id, p]));

export interface SampleOptions {
  /** Milliseconds each answer waits. The wait ends early if the question is dropped. */
  delayMs?: number;
  /** Reject each answer with an ordinary error instead of answering. */
  fail?: boolean;
}

const TIERS: Record<"roster" | "fit" | "era" | "sim", Tier[]> = {
  roster: ["pbp", "rotation", "box"],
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

function ratingsFor(question: string, salt: string): Ratings {
  const u = (name: string): number => unitFor(question, `${salt}.${name}`);
  return {
    net: estimate(-12 + 24 * u("net"), 7),
    ortg: estimate(110 + 10 * u("ortg"), 6),
    drtg: estimate(110 + 10 * u("drtg"), 6),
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

function changeAnswer(question: string): ChangeAnswer {
  const before = ratingsFor(question, "before");
  const after = ratingsFor(question, "after");
  return { tiers: TIERS.roster, before, after, change: changeOf(before, after) };
}

/** The first problem with a roster's minutes or size, or null when they are fine. */
function rosterProblem(slots: readonly Slot[]): Problem | null {
  if (slots.length < MIN_PLAYERS) return { kind: "too_few_players", count: slots.length };
  return playerMinutesProblem(slots) ?? totalMinutesProblem(slots);
}

function playerMinutesProblem(slots: readonly Slot[]): Problem | null {
  const over = slots.find((slot) => slot.minutes > MAX_MINUTES);
  if (over === undefined) return null;
  return { kind: "minutes_player", playerId: over.playerId, minutes: over.minutes };
}

function totalMinutesProblem(slots: readonly Slot[]): Problem | null {
  const total = slots.reduce((sum, slot) => sum + slot.minutes, 0);
  return Math.abs(total - TEAM_MINUTES) > MINUTES_TOLERANCE
    ? { kind: "minutes_total", total }
    : null;
}

function problemOr<T>(problem: Problem | null, value: () => T): Outcome<T> {
  return problem === null ? { ok: true, value: value() } : { ok: false, problem };
}

/** A player is rated when the data has his offence and defence; the rest get no impact. */
function isRated(playerId: number): boolean {
  const player = PLAYERS.get(playerId);
  return player !== undefined && player.o !== null && player.d !== null;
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

/** Usage and its cost for five on the floor; null with fewer than five or an unknown usage. */
function fiveUsageOf(floor: readonly number[], question: string): TeamAnswer["fiveUsage"] {
  if (floor.length !== 5) return null;
  const known = floor.every((id) => PLAYERS.get(id)?.usg !== null && PLAYERS.has(id));
  if (!known) return null;
  return {
    total: 0.9 + 0.2 * unitFor(question, "usage.total"),
    cost: 1 + 3 * unitFor(question, "usage.cost"),
  };
}

function tradeAnswer(question: string): TradeAnswer {
  return { a: changeAnswer(`${question}|a`), b: changeAnswer(`${question}|b`) };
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

function eraProblem(state: EraState): Problem | null {
  for (const season of [state.from, state.to]) {
    if (season === NOT_RECORDED) return { kind: "not_recorded", season };
  }
  return null;
}

function eraAnswer(state: EraState, question: string): EraAnswer {
  const stats: (EraStat | "fg3_pct")[] = [...ERA_STATS, "fg3_pct"];
  const rows = stats.map((stat) => {
    const u = (name: string): number => unitFor(question, `${stat}.${name}`);
    const share = stat === "fg3_pct";
    const then = state.from === null ? null : share ? 0.3 + 0.1 * u("then") : 1 + 24 * u("then");
    const translated =
      then === null || state.to === null
        ? null
        : estimate(then * (0.8 + 0.4 * u("translated")), share ? 0.03 : then * 0.15);
    return { stat, then, translated, aboveReal: state.to !== null && u("above") < 0.2 };
  });
  return { tiers: TIERS.era, rows };
}

/**
 * Whole-game counts for each weight, adding up to `total`. The largest fractional parts get the
 * games left over (the earlier margin first on a tie).
 */
function wholeGames(weights: readonly number[], total: number): number[] {
  const sum = weights.reduce((acc, w) => acc + w, 0);
  const exact = weights.map((w) => (total * w) / sum);
  const counts = exact.map((x) => Math.floor(x));
  let missing = total - counts.reduce((acc, n) => acc + n, 0);
  const byRest = exact
    .map((x, i) => ({ i, rest: x - Math.floor(x) }))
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
  const weights = points.map((m) => Math.exp(-((m - mu) ** 2) / (2 * MARGIN_SD ** 2)));
  const counts = wholeGames(weights, GAMES);
  const margins = points.map((margin, i) => ({ margin, games: counts[i] ?? 0 }));
  const mean = margins.reduce((sum, m) => sum + m.margin * m.games, 0) / GAMES;
  const wonAtHome = margins.filter((m) => m.margin > 0).reduce((sum, m) => sum + m.games, 0);
  return {
    tiers: TIERS.sim,
    homeWins: wonAtHome / GAMES,
    margin: {
      point: mean,
      lo: quantile(margins, 0.025),
      hi: quantile(margins, 0.975),
    },
    margins,
    games: GAMES,
    seed: state.seed,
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
      problemOr(rosterProblem(s.slots), () => teamAnswer(s, key)),
    ),
    swap: question<SwapState, ChangeAnswer>(options, "swap", (s, key) =>
      problemOr(rosterProblem(s.slots), () => changeAnswer(key)),
    ),
    trade: question<TradeState, TradeAnswer>(options, "trade", (s, key) =>
      problemOr(playerMinutesProblem(s.minutes), () => tradeAnswer(key)),
    ),
    fit: question<FitState, FitAnswer>(options, "fit", (_s, key) => ({
      ok: true,
      value: fitAnswer(key),
    })),
    era: question<EraState, EraAnswer>(options, "era", (s, key) =>
      problemOr(eraProblem(s), () => eraAnswer(s, key)),
    ),
    simulate: question<SimState, SimAnswer>(options, "simulate", (s, key) =>
      problemOr(rosterProblem(s.home.slots) ?? rosterProblem(s.away.slots), () =>
        simAnswer(s, key),
      ),
    ),
  };
}

/** The sample engine with no delay and no failure. */
export const sampleEngine: Engine = sampleEngineWith({});
