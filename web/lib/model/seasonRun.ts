/**
 * What the season worker runs for one request. Kept apart from the worker's message wiring so
 * that it can be tested without a Worker: a rejected input comes back as an error reply.
 */
import type { SeasonOutput } from "./season";
import { simulateSeason } from "./season";
import type { SeasonReply, SeasonRequest } from "./seasonClient";

/** Runs one season request. A rejected input comes back as an error reply, never as a throw. */
export function runSeasonRequest(request: SeasonRequest): SeasonReply {
  try {
    const answer: SeasonOutput = simulateSeason(request.input);
    return { answer };
  } catch (error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) };
  }
}
