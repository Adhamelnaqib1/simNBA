/**
 * What the tool pages show, and who answers their questions.
 *
 * Pages never calculate: they send their state to an `Engine` and draw the answer. A value that
 * is not known is null. It is never 0.
 */
import type { EraStat, Tier } from "@/lib/data/types";
import type {
  EraState,
  FitState,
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

/** Why there is no answer. The page words it; the engine only says what is wrong. */
export type Problem =
  | { readonly kind: "not_connected" }
  | { readonly kind: "minutes_total"; readonly total: number }
  | { readonly kind: "minutes_player"; readonly playerId: number; readonly minutes: number }
  | { readonly kind: "too_few_players"; readonly count: number }
  | { readonly kind: "not_recorded"; readonly season: string };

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
   * Usage of the five on the floor added up (1 is 100%), and points per 100 possessions that
   * cutting it to 100% costs. Null when fewer than five are on the floor or a usage is unknown.
   */
  readonly fiveUsage: { readonly total: number; readonly cost: number } | null;
}

export interface ChangeAnswer extends Sourced {
  readonly before: Ratings;
  readonly after: Ratings;
  readonly change: Ratings;
}

export interface TradeAnswer {
  readonly a: ChangeAnswer;
  readonly b: ChangeAnswer;
}

export interface FitAnswer extends Sourced {
  /** Multiplier on the player's rate; 1 is no change. */
  readonly stats: readonly {
    readonly stat: EraStat;
    readonly side: "o" | "d";
    readonly factor: Estimate;
  }[];
}

export interface EraAnswer extends Sourced {
  /** Per 36 minutes; `fg3_pct` is a fraction. */
  readonly rows: readonly {
    readonly stat: EraStat | "fg3_pct";
    readonly then: number | null;
    readonly translated: Estimate | null;
    /** The translated value is above every real season of the target year. */
    readonly aboveReal: boolean;
  }[];
}

export interface SimAnswer extends Sourced {
  /** Share of the simulated games the home team won, 0 to 1. */
  readonly homeWins: number;
  /** Home points minus away points: average and the middle 95% of games. */
  readonly margin: Estimate;
  /** Games per margin, one entry per whole point, ascending. */
  readonly margins: readonly { readonly margin: number; readonly games: number }[];
  readonly games: number;
  readonly seed: number;
}

/** Answers the tools' questions. Every call rejects with an AbortError once `signal` aborts. */
export interface Engine {
  team(state: TeamState, signal: AbortSignal): Promise<Outcome<TeamAnswer>>;
  swap(state: SwapState, signal: AbortSignal): Promise<Outcome<ChangeAnswer>>;
  trade(state: TradeState, signal: AbortSignal): Promise<Outcome<TradeAnswer>>;
  fit(state: FitState, signal: AbortSignal): Promise<Outcome<FitAnswer>>;
  era(state: EraState, signal: AbortSignal): Promise<Outcome<EraAnswer>>;
  simulate(state: SimState, signal: AbortSignal): Promise<Outcome<SimAnswer>>;
}
