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
  SeasonAnswer,
  Side,
  SimAnswer,
  TeamAnswer,
  TradeAnswer,
} from "@/lib/results/types";
import type {
  EraState,
  FitState,
  SeasonState,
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

const TIERS: Record<"roster" | "trade" | "fit" | "era" | "sim" | "season", Tier[]> = {
  roster: ["pbp", "rotation", "box"],
  trade: ["pbp", "rotation", "box"],
  fit: ["pbp", "shot zones"],
  era: ["box"],
  season: ["pbp", "rotation"],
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

/** The outcome for a question that still needs a choice. */
function incomplete<T>(): Outcome<T> {
  return { ok: false, problem: { kind: "incomplete" } };
}

/** The answer, or `incomplete` while a choice the question needs is still missing. */
function incompleteIf<T>(missing: boolean, value: () => Outcome<T>): Outcome<T> {
  return missing ? incomplete() : value();
}

/**
 * A side with no base team and no players is not chosen yet. A roster alone is enough: a team
 * built from scratch has no base team but still has a full roster to answer for.
 */
function unchosen(side: { readonly team: number | null; readonly slots: readonly Slot[] }): boolean {
  return side.team === null && side.slots.length === 0;
}

/** The system fit for one player: a player the data does not know, or one with no fit data, is a problem. */
function fitOutcome(playerId: number, question: string): Outcome<FitAnswer> {
  if (!PLAYERS.has(playerId)) return { ok: false, problem: { kind: "unknown_player", playerId } };
  if (playerId === NO_FIT_DATA_PLAYER) {
    return { ok: false, problem: { kind: "no_player_data", playerId } };
  }
  return { ok: true, value: fitAnswer(question) };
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

/** Whether a player is on a team's roster in the data. */
function onRoster(teamId: number, playerId: number): boolean {
  return (TEAMS.get(teamId)?.roster ?? []).some((slot) => slot.playerId === playerId);
}

/**
 * The first problem with a trade: a player listed twice, or a player who is not on the team he
 * leaves (a player the data does not know is on no roster, so he is caught here too). Then the
 * minutes and the rosters the trade leaves.
 */
function tradeProblem(state: TradeState, a: number, b: number): Problem | null {
  const moving = [...state.aOut, ...state.bOut];
  const repeated = moving.find((id, i) => moving.indexOf(id) !== i);
  if (repeated !== undefined) return { kind: "duplicate_player", playerId: repeated };
  const stranger =
    state.aOut.find((id) => !onRoster(a, id)) ?? state.bOut.find((id) => !onRoster(b, id));
  if (stranger !== undefined) return { kind: "unknown_player", playerId: stranger };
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
  const afterA = rosterAfter(a, state.aOut, state.bOut);
  if (afterA.length < MIN_PLAYERS) {
    return { kind: "too_few_players", count: afterA.length, side: "a" };
  }
  const afterB = rosterAfter(b, state.bOut, state.aOut);
  if (afterB.length < MIN_PLAYERS) {
    return { kind: "too_few_players", count: afterB.length, side: "b" };
  }
  return null;
}

/** Each side's unrated players are those on its own roster after the trade, not the other team's. */
function tradeAnswer(state: TradeState, a: number, b: number, question: string): TradeAnswer {
  const unratedA = unratedOf(rosterAfter(a, state.aOut, state.bOut).map((slot) => slot.playerId));
  const unratedB = unratedOf(rosterAfter(b, state.bOut, state.aOut).map((slot) => slot.playerId));
  return {
    a: changeAnswer(`${question}|a`, unratedA),
    b: changeAnswer(`${question}|b`, unratedB),
  };
}

function tradeOutcome(state: TradeState, question: string): Outcome<TradeAnswer> {
  const { a, b } = state;
  const nobodyMoves = state.aOut.length === 0 && state.bOut.length === 0;
  if (a === null || b === null || a === b || nobodyMoves) return incomplete();
  return problemOr(tradeProblem(state, a, b), () => tradeAnswer(state, a, b, question));
}

/**
 * The first problem with a swap: the roster, then `out` on it, then `incoming` known and new to
 * it. A swap's unrated players are those on the roster and the incoming one.
 */
function swapProblem(slots: readonly Slot[], out: number, incoming: number): Problem | null {
  const roster = rosterProblem(slots);
  if (roster !== null) return roster;
  if (!slots.some((slot) => slot.playerId === out)) return { kind: "unknown_player", playerId: out };
  if (!PLAYERS.has(incoming)) return { kind: "unknown_player", playerId: incoming };
  if (slots.some((slot) => slot.playerId === incoming)) {
    return { kind: "duplicate_player", playerId: incoming };
  }
  return null;
}

function swapOutcome(state: SwapState, question: string): Outcome<ChangeAnswer> {
  if (unchosen(state) || state.out === null || state.in === null) return incomplete();
  const out = state.out;
  const incoming = state.in;
  return problemOr(swapProblem(state.slots, out, incoming), () =>
    changeAnswer(
      question,
      unratedOf([...state.slots.map((slot) => slot.playerId), incoming]),
    ),
  );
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

/**
 * The fixed player has no record in the start season. Only the start is checked: he can be
 * translated into any season, including one he did not play.
 */
function eraProblem(state: EraState): Problem | null {
  if (state.player !== DID_NOT_PLAY_PLAYER || state.from !== DID_NOT_PLAY_SEASON) return null;
  return { kind: "did_not_play", playerId: DID_NOT_PLAY_PLAYER, season: state.from };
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

/**
 * Each side's own roster checks come first. Then a player on both sides is named once, by id:
 * a side adds nothing, since he is on both teams.
 */
function simulationProblem(state: SimState): Problem | null {
  const own = rosterProblem(state.home.slots, "home") ?? rosterProblem(state.away.slots, "away");
  if (own !== null) return own;
  const homeIds = new Set(state.home.slots.map((slot) => slot.playerId));
  const shared = state.away.slots.find((slot) => homeIds.has(slot.playerId));
  return shared === undefined ? null : { kind: "duplicate_player", playerId: shared.playerId };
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

/** The fixture's four teams: two per conference, and each team's sample mean wins (they add to 12). */
const SEASON_ROWS: readonly { teamId: number; conf: "East" | "West"; mean: number }[] = [
  { teamId: 1, conf: "East", mean: 3.5 },
  { teamId: 2, conf: "East", mean: 2.5 },
  { teamId: 3, conf: "West", mean: 3.5 },
  { teamId: 4, conf: "West", mean: 2.5 },
];
/** The team a sample season builds when the state names no team to replace. */
const SAMPLE_FIRST_TEAM = 1;
/** Each team plays six games in the season fixture, so twelve games are played in all. */
const SEASON_GAMES = 6;

/**
 * A fixed season answer for the fixture's four teams. The numbers agree with the season fixture:
 * six games each, wins within 0 to 6, the means adding to 12, and the win counts adding to the
 * simulated seasons. Only the replaced team's row is built, as in the real answer.
 */
function seasonSample(state: SeasonState): SeasonAnswer {
  const replaced = SEASON_ROWS.some((row) => row.teamId === state.replaces)
    ? state.replaces
    : SAMPLE_FIRST_TEAM;
  const table = SEASON_ROWS.map((row) => ({
    teamId: row.teamId,
    conf: row.conf,
    wins: { point: row.mean, lo: row.mean - 2.5, hi: row.mean + 2.5 },
    record: null,
    built: row.teamId === replaced,
  }));
  const built = table.find((row) => row.built);
  const seasons = 2000;
  return {
    tiers: TIERS.season,
    wins: built?.wins ?? { point: 0, lo: 0, hi: 0 },
    games: SEASON_GAMES,
    winCounts: [
      { wins: 1, seasons: 100 },
      { wins: 2, seasons: 300 },
      { wins: 3, seasons: 600 },
      { wins: 4, seasons: 600 },
      { wins: 5, seasons: 300 },
      { wins: 6, seasons: 100 },
    ],
    place: { average: 1.5, first: 0.5, topEight: 1 },
    table,
    seasons,
    seed: state.seed,
    unrated: [],
  };
}

/** The sample engine with the given delay or failure, for the loading and error states. */
export function sampleEngineWith(options: SampleOptions): Engine {
  return {
    team: question<TeamState, TeamAnswer>(options, "team", (s, key) =>
      incompleteIf(unchosen(s), () => problemOr(rosterProblem(s.slots), () => teamAnswer(s, key))),
    ),
    swap: question<SwapState, ChangeAnswer>(options, "swap", swapOutcome),
    trade: question<TradeState, TradeAnswer>(options, "trade", tradeOutcome),
    fit: question<FitState, FitAnswer>(options, "fit", (s, key) =>
      s.player === null || s.team === null
        ? incomplete()
        : fitOutcome(s.player, key),
    ),
    era: question<EraState, EraAnswer>(options, "era", (s, key) =>
      incompleteIf(s.player === null || s.from === null || s.to === null, () =>
        problemOr(eraProblem(s), () => eraAnswer(s, key)),
      ),
    ),
    simulate: question<SimState, SimAnswer>(options, "simulate", (s, key) =>
      incompleteIf(unchosen(s.home) || unchosen(s.away), () =>
        problemOr(simulationProblem(s), () => simAnswer(s, key)),
      ),
    ),
    season: question<SeasonState, SeasonAnswer>(options, "season", (s) =>
      incompleteIf(s.team === null || s.in === null, () => ({ ok: true, value: seasonSample(s) })),
    ),
  };
}

/** The sample engine with no delay and no failure. */
export const sampleEngine: Engine = sampleEngineWith({});
