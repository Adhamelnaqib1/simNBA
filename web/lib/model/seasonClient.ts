/**
 * Runs the season simulation in a dedicated worker, so the page stays responsive while it runs.
 * Each call gets its own worker; aborting the signal ends that worker at once and rejects with an
 * AbortError. A new run is started by the caller, which aborts the previous one.
 *
 * This follows simulateClient.ts; the two stay separate because the season answer carries typed
 * arrays and the simulator's client is typed to its own input.
 */
import type { SeasonInput, SeasonOutput } from "./season";
import type { WorkerPort } from "./simulateClient";

/** Message sent to the worker. */
export interface SeasonRequest {
  readonly input: SeasonInput;
}

/** Message the worker posts back: the answer, or the text of the error it stopped with. */
export type SeasonReply = { readonly answer: SeasonOutput } | { readonly error: string };

function abortError(): DOMException {
  return new DOMException("The season simulation was aborted", "AbortError");
}

function isReply(data: unknown): data is SeasonReply {
  return typeof data === "object" && data !== null && ("answer" in data || "error" in data);
}

/**
 * Runs one season simulation on a worker made by `makeWorker`. Resolves with the output, rejects
 * with the worker's error, or rejects with an AbortError (and ends the worker) when `signal` aborts.
 */
export function runSeasonInWorker(
  makeWorker: () => WorkerPort,
  input: SeasonInput,
  signal: AbortSignal,
): Promise<SeasonOutput> {
  return new Promise<SeasonOutput>((resolve, reject) => {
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
        reject(new Error("season worker sent an unexpected reply"));
      } else if ("error" in data) {
        reject(new Error(data.error));
      } else {
        resolve(data.answer);
      }
    };
    worker.onerror = (event) => {
      settle();
      reject(new Error(event.message || "season worker failed"));
    };
    worker.onmessageerror = () => {
      settle();
      reject(new Error("season worker sent a message that could not be read"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    const request: SeasonRequest = { input };
    try {
      worker.postMessage(request);
    } catch (error: unknown) {
      // The request could not be cloned (a DataCloneError): the worker is useless, so end it.
      settle();
      reject(error instanceof Error ? error : new Error(String(error)));
    }
  });
}

/** Runs the season simulation in a new worker, which Next.js bundles from season.worker.ts. */
export function seasonInWorker(input: SeasonInput, signal: AbortSignal): Promise<SeasonOutput> {
  return runSeasonInWorker(
    () => new Worker(new URL("./season.worker.ts", import.meta.url), { type: "module" }),
    input,
    signal,
  );
}
