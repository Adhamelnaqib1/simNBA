/**
 * Runs the simulator in a dedicated worker, so the page stays responsive while it runs. Each call
 * gets its own worker; aborting the signal ends that worker at once and rejects with an
 * AbortError. A new run is started by the caller, which aborts the previous one.
 */
import type { SimAnswer } from "@/lib/results/types";

import type { SimInput } from "./simulate";

/** The answer a run produces: everything but the caller's tiers and unrated list. */
export type SimOutput = Omit<SimAnswer, "tiers" | "unrated">;

/** Message sent to the worker. */
export interface SimRequest {
  readonly input: SimInput;
}

/** Message the worker posts back: the answer, or the text of the error it stopped with. */
export type SimReply = { readonly answer: SimOutput } | { readonly error: string };

/** The part of a Worker the client uses; a test can supply a stand-in. */
export interface WorkerPort {
  postMessage(message: unknown): void;
  terminate(): void;
  onmessage: ((event: MessageEvent) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror: ((event: MessageEvent) => void) | null;
}

function abortError(): DOMException {
  return new DOMException("The simulation was aborted", "AbortError");
}

function isReply(data: unknown): data is SimReply {
  return typeof data === "object" && data !== null && ("answer" in data || "error" in data);
}

/**
 * Runs one simulation on a worker made by `makeWorker`. Resolves with the answer, rejects with the
 * worker's error, or rejects with an AbortError (and ends the worker) when `signal` aborts.
 */
export function runInWorker(
  makeWorker: () => WorkerPort,
  input: SimInput,
  signal: AbortSignal,
): Promise<SimOutput> {
  return new Promise<SimOutput>((resolve, reject) => {
    if (signal.aborted) {
      reject(abortError());
      return;
    }
    const worker = makeWorker();
    const settle = (): void => {
      signal.removeEventListener("abort", onAbort);
      worker.terminate();
    };
    const onAbort = (): void => {
      settle();
      reject(abortError());
    };
    worker.onmessage = (event) => {
      settle();
      const data: unknown = event.data;
      if (!isReply(data)) {
        reject(new Error("simulation worker sent an unexpected reply"));
      } else if ("error" in data) {
        reject(new Error(data.error));
      } else {
        resolve(data.answer);
      }
    };
    worker.onerror = (event) => {
      settle();
      reject(new Error(event.message || "simulation worker failed"));
    };
    worker.onmessageerror = () => {
      settle();
      reject(new Error("simulation worker sent a message that could not be read"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    const request: SimRequest = { input };
    try {
      worker.postMessage(request);
    } catch (error: unknown) {
      // The request could not be cloned (a DataCloneError): the worker is useless, so end it.
      settle();
      reject(error instanceof Error ? error : new Error(String(error)));
    }
  });
}

/** Runs the simulation in a new worker, which Next.js bundles from simulate.worker.ts. */
export function simulateInWorker(input: SimInput, signal: AbortSignal): Promise<SimOutput> {
  return runInWorker(
    () => new Worker(new URL("./simulate.worker.ts", import.meta.url), { type: "module" }),
    input,
    signal,
  );
}
