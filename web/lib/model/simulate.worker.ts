/**
 * The simulator's worker: runs `simulate` on the request and posts back the answer or the error
 * text. The usage adjustment U(L) is a function, which a message cannot carry, so the worker builds
 * it from `usage` and `curve`. Until ./usage is connected, `usageNotConnected` stands in and fails
 * every run with a clear message; connecting the real function replaces only that stub.
 */
import { simulate } from "./simulate";
import type { SimReply, SimRequest } from "./simulateClient";

/** Stand-in for U(L) from the usage curve, until ./usage is connected. */
function usageNotConnected(): number {
  throw new Error("usage curve not connected");
}

self.addEventListener("message", (event: MessageEvent<SimRequest>) => {
  const reply: SimReply = runSafely(event.data);
  self.postMessage(reply);
});

function runSafely(request: SimRequest): SimReply {
  try {
    return { answer: simulate(request.input, usageNotConnected) };
  } catch (error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) };
  }
}
