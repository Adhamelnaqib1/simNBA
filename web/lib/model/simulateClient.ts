/**
 * Runs the simulator in a dedicated worker, so the page stays responsive while it runs. The
 * worker's mechanics are in ./runInWorker; this file types the simulator's request and answer.
 */
import type { SimAnswer } from "@/lib/results/types";

import { type WorkerReply, runInWorker } from "./runInWorker";
import type { SimInput } from "./simulate";

/** The answer a run produces: everything but the caller's tiers and unrated list. */
export type SimOutput = Omit<SimAnswer, "tiers" | "unrated">;

/** Message sent to the worker. */
export interface SimRequest {
  readonly input: SimInput;
}

/** Message the worker posts back: the answer, or the text of the error it stopped with. */
export type SimReply = WorkerReply<SimOutput>;

/** Runs the simulation in a new worker, which Next.js bundles from simulate.worker.ts. */
export function simulateInWorker(input: SimInput, signal: AbortSignal): Promise<SimOutput> {
  return runInWorker<SimInput, SimOutput>(
    () => new Worker(new URL("./simulate.worker.ts", import.meta.url), { type: "module" }),
    input,
    signal,
  );
}
