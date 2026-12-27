/**
 * Runs one request on a dedicated Worker and resolves with the worker's answer. The simulator and
 * the season model both use it, so both end their worker the same way: when an answer or an error
 * comes back, when the request cannot be posted, when the worker fails or sends a message that
 * cannot be read, and at once when the signal aborts. A new run is started by the caller.
 */

/** The part of a Worker the helper uses; a test can supply a stand-in. */
export interface WorkerPort {
  postMessage(message: unknown): void;
  terminate(): void;
  onmessage: ((event: MessageEvent) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror: ((event: MessageEvent) => void) | null;
}

/** What a worker posts back: the answer, or the text of the error it stopped with. */
export type WorkerReply<O> = { readonly answer: O } | { readonly error: string };

function abortError(): DOMException {
  return new DOMException("The run was aborted", "AbortError");
}

function isReply(data: unknown): data is WorkerReply<unknown> {
  return typeof data === "object" && data !== null && ("answer" in data || "error" in data);
}

/**
 * Runs one request on a worker made by `makeWorker`, which receives the input as `{ input }`.
 * Resolves with the answer, rejects with the worker's error, or rejects with an AbortError (and
 * ends the worker) when `signal` aborts. The worker is ended exactly once, whichever comes first.
 */
export function runInWorker<I, O = unknown>(
  makeWorker: () => WorkerPort,
  input: I,
  signal: AbortSignal,
): Promise<O> {
  return new Promise<O>((resolve, reject) => {
    if (signal.aborted) {
      reject(abortError());
      return;
    }
    const worker = makeWorker();
    // Whichever way the run ends first ends the worker; a late message or a second error changes nothing.
    let finished = false;
    const finish = (): boolean => {
      if (finished) return false;
      finished = true;
      signal.removeEventListener("abort", onAbort);
      worker.terminate();
      return true;
    };
    const onAbort = (): void => {
      if (finish()) reject(abortError());
    };
    worker.onmessage = (event) => {
      if (!finish()) return;
      const data: unknown = event.data;
      if (!isReply(data)) {
        reject(new Error("worker sent an unexpected reply"));
      } else if ("error" in data) {
        reject(new Error(data.error));
      } else {
        resolve(data.answer as O);
      }
    };
    worker.onerror = (event) => {
      if (finish()) reject(new Error(event.message || "worker failed"));
    };
    worker.onmessageerror = () => {
      if (finish()) reject(new Error("worker sent a message that could not be read"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    try {
      worker.postMessage({ input });
    } catch (error: unknown) {
      // The request could not be cloned (a DataCloneError): the worker is useless, so end it.
      finish();
      reject(error instanceof Error ? error : new Error(String(error)));
    }
  });
}
