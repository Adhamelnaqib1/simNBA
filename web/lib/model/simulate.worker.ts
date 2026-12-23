/**
 * The simulator's worker: runs one request and posts back the answer or the error text. All of
 * the work is in ./simulateRun, which is tested without a Worker; this file only wires messages.
 */
import type { SimRequest } from "./simulateClient";
import { runSimulation } from "./simulateRun";

self.addEventListener("message", (event: MessageEvent<SimRequest>) => {
  self.postMessage(runSimulation(event.data));
});
