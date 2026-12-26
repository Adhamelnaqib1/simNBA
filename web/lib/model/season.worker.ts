/**
 * The season worker: runs one request and posts back the wins and places or the error text. All of
 * the work is in ./seasonRun, which is tested without a Worker; this file only wires messages.
 */
import type { SeasonRequest } from "./seasonClient";
import { runSeasonRequest } from "./seasonRun";

self.addEventListener("message", (event: MessageEvent<SeasonRequest>) => {
  self.postMessage(runSeasonRequest(event.data));
});
