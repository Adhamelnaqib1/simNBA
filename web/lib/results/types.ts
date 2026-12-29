/**
 * What the tool pages show, and who answers their questions.
 *
 * Pages never calculate: they send their state to an `Engine` and draw the answer. A value that
 * is not known is null. It is never 0.
 */
import type { Conference, EraStat, Tier } from "@/lib/data/types";
import type {
  EraState,
  FitState,
  SeasonState,
  SimState,
  SwapState,
  TeamState,
  TradeState,
} from "@/lib/state/url";

/** A point with the two ends of its likely range. */
export interface Estimate {
  readonly point: number;
  readonly lo: number;
  readonly hi: number;
}

/** Points per 100 possessions. A lower drtg is better. */
export interface Ratings {
  readonly net: Estimate;
  readonly ortg: Estimate;
  readonly drtg: Estimate;
}

/** The team a problem is about, on pages with two teams. */
export type Side = "home" | "away" | "a" | "b";

/**
 * Why there is no answer. The page words it; the engine only says what is wrong. A page asks
 * nothing (`ask` is null) while something is still to be chosen; an engine that is asked anyway
 * answers `incomplete`. A file that cannot be loaded is a rejection, not a problem.
 */
export type Problem =
  | { readonly kind: "incomplete" }
  | { readonly kind: "minutes_total"; readonly total: number; readonly side?: Side }
  | {
      readonly kind: "minutes_player";
      readonly playerId: number;
      readonly minutes: number;
      readonly side?: Side;
    }
  | { readonly kind: "too_few_players"; readonly count: number; readonly side?: Side }
  | { readonly kind: "duplicate_player"; readonly playerId: number }
  | { readonly kind: "unknown_player"; readonly playerId: number }
  /** The player is known, but the data this tool needs about him is missing. */
  | { readonly kind: "no_player_data"; readonly playerId: number }
  | { readonly kind: "did_not_play"; readonly playerId: number; readonly season: string };

export type Outcome<T> =
  | { readonly ok: true; readonly value: T }
  | { readonly ok: false; readonly problem: Problem };

interface Sourced {
  /** Data tiers the answer uses. Every page names them. */
  readonly tiers: readonly Tier[];
}

export interface TeamAnswer extends Sourced {
  readonly ratings: Ratings;
  /** Each player's own impact; null for a player with no rating. */
  readonly players: readonly { readonly playerId: number; readonly impact: Estimate | null }[];
  /**
   * Usage of the five on the floor added up (1 is 100%), and the points per 100 possessions
   * that bringing it to 100% changes: negative is a loss, positive a gain. A description of the
   * five, not a forecast, so it has no range. Null when fewer than five are on the floor or a
   * usage is unknown.
   */
  readonly fiveUsage: { readonly total: number; readonly effect: number } | null;
}

export interface ChangeAnswer extends Sourced {
  /** Players in it without a rating. They count as 0, and the page says so. */
  readonly unrated: readonly number[];
  readonly before: Ratings;
  readonly after: Ratings;
  /** after minus before; a positive net or offence is better, a negative defence is better. */
  readonly change: Ratings;
}

export interface TradeAnswer {
  readonly a: ChangeAnswer;
  readonly b: ChangeAnswer;
}

export interface FitAnswer extends Sourced {
  /**
   * Multiplier against a team of average style (all axes 0), not against the player's own team or
   * his recorded rate; 1 is no change.
   */
  readonly stats: readonly {
    readonly stat: EraStat;
    readonly side: "o" | "d";
    readonly factor: Estimate;
  }[];
}

export interface EraAnswer extends Sourced {
  /** The player's minutes per game in the start season: the minutes every row is scaled to. */
  readonly minutesPerGame: number;
  /** Per game at `minutesPerGame`; `fg3_pct` is a fraction. */
  readonly rows: readonly {
    readonly stat: EraStat | "fg3_pct";
    /**
     * The recorded rate at `minutesPerGame`; null when the season did not record it. When a stat
     * was recorded in only some games (mostly 1980-81 to 1982-83), the rate is from those games.
     */
    readonly then: number | null;
    readonly translated: Estimate | null;
    /** The upper end is above every regular player's rate in the target season. False without a value. */
    readonly aboveReal: boolean;
  }[];
}

export interface SimAnswer extends Sourced {
  /**
   * Home win chance, 0 to 1. The range is the noise of simulating a limited number of games,
   * nothing else; the uncertainty of the ratings is already averaged into the point.
   */
  readonly homeWins: Estimate;
  /** Home points minus away points: average and the middle 95% of games. */
  readonly margin: Estimate;
  /**
   * Games per margin, one entry per whole point, ascending. A game still level after the last
   * overtime stands at 0 and counts as half a win for each side.
   */
  readonly margins: readonly { readonly margin: number; readonly games: number }[];
  readonly games: number;
  readonly seed: number;
  /** Where each side's fives came from: real five-man units, or sampled from the minutes. */
  readonly lineups: { readonly home: "real" | "sampled"; readonly away: "real" | "sampled" };
  /** Players in it without a rating. They count as 0, and the page says so. */
  readonly unrated: readonly number[];
}

/**
 * A whole season: the built team and every other team of the season, played on the season's own
 * schedule. Wins are over simulated seasons; the ranges are the spread of those, not a forecast.
 */
export interface SeasonAnswer extends Sourced {
  /** Mean wins of the built team, with the middle 95% of simulated seasons. */
  readonly wins: Estimate;
  /** Regular-season games the team plays. */
  readonly games: number;
  /** Simulated seasons per win total, ascending. */
  readonly winCounts: readonly { readonly wins: number; readonly seasons: number }[];
  /**
   * The built team's place in its conference, 1 to 15. `average` is the mean place; `first` and
   * `topEight` are the shares of simulated seasons, from 0 to 1.
   */
  readonly place: { readonly average: number; readonly first: number; readonly topEight: number };
  /** Every team of the season: its mean wins and its record once the season is over. */
  readonly table: readonly {
    readonly teamId: number;
    readonly conf: Conference;
    readonly wins: Estimate;
    readonly record: { readonly w: number; readonly l: number } | null;
    /** True for the team the user built. */
    readonly built: boolean;
  }[];
  /** Simulated seasons. */
  readonly seasons: number;
  readonly seed: number;
  /** Players in the built team without a rating. They count as 0, and the page says so. */
  readonly unrated: readonly number[];
}

/** Answers the tools' questions. Every call rejects with an AbortError once `signal` aborts. */
export interface Engine {
  team(state: TeamState, signal: AbortSignal): Promise<Outcome<TeamAnswer>>;
  swap(state: SwapState, signal: AbortSignal): Promise<Outcome<ChangeAnswer>>;
  trade(state: TradeState, signal: AbortSignal): Promise<Outcome<TradeAnswer>>;
  fit(state: FitState, signal: AbortSignal): Promise<Outcome<FitAnswer>>;
  era(state: EraState, signal: AbortSignal): Promise<Outcome<EraAnswer>>;
  simulate(state: SimState, signal: AbortSignal): Promise<Outcome<SimAnswer>>;
  season(state: SeasonState, signal: AbortSignal): Promise<Outcome<SeasonAnswer>>;
}
