/**
 * Runs the season simulation in a dedicated worker, so the page stays responsive while it runs.
 * The worker's mechanics are in ./runInWorker; this file types the season request and answer.
 */
import { type WorkerReply, runInWorker } from "./runInWorker";
import type { SeasonInput, SeasonOutput } from "./season";

/** Message sent to the worker. */
export interface SeasonRequest {
  readonly input: SeasonInput;
}

/** Message the worker posts back: the answer, or the text of the error it stopped with. */
export type SeasonReply = WorkerReply<SeasonOutput>;

/** Runs the season simulation in a new worker, which Next.js bundles from season.worker.ts. */
export function seasonInWorker(input: SeasonInput, signal: AbortSignal): Promise<SeasonOutput> {
  return runInWorker<SeasonInput, SeasonOutput>(
    () => new Worker(new URL("./season.worker.ts", import.meta.url), { type: "module" }),
    input,
    signal,
  );
}
