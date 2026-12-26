/**
 * The worker helper both the simulator and the season model run through, tested with a stand-in
 * worker: every way a run can end ends the worker exactly once, and the abort listener is removed
 * as soon as the run has settled.
 */
import { describe, expect, it, vi } from "vitest";

import { type WorkerPort, runInWorker } from "@/lib/model/runInWorker";

class FakePort implements WorkerPort {
  readonly posted: unknown[] = [];
  terminations = 0;
  /** When set, postMessage throws it, as a DataCloneError would. */
  postError: Error | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: ((event: MessageEvent) => void) | null = null;
  postMessage(message: unknown): void {
    if (this.postError !== null) throw this.postError;
    this.posted.push(message);
  }
  terminate(): void {
    this.terminations += 1;
  }
}

/** A payload that is not the simulator's, to show the helper is generic. */
interface Ask {
  readonly n: number;
}

describe("runInWorker", () => {
  it("posts the input as { input } and resolves with the worker's answer, ending the worker once", async () => {
    const port = new FakePort();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, new AbortController().signal);
    expect(port.posted).toEqual([{ input: { n: 3 } }]);
    port.onmessage?.({ data: { answer: "three" } } as MessageEvent);
    await expect(run).resolves.toBe("three");
    expect(port.terminations).toBe(1);
  });

  it("rejects with the worker's error text and ends the worker once", async () => {
    const port = new FakePort();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, new AbortController().signal);
    port.onmessage?.({ data: { error: "n is too large" } } as MessageEvent);
    await expect(run).rejects.toThrow("n is too large");
    expect(port.terminations).toBe(1);
  });

  it("rejects with the event's message when the worker fails, and ends it once", async () => {
    const port = new FakePort();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, new AbortController().signal);
    port.onerror?.({ message: "worker crashed" } as ErrorEvent);
    await expect(run).rejects.toThrow("worker crashed");
    expect(port.terminations).toBe(1);
  });

  it("rejects with a generic message when the failure has no text, and ends the worker once", async () => {
    const port = new FakePort();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, new AbortController().signal);
    port.onerror?.({ message: "" } as ErrorEvent);
    await expect(run).rejects.toThrow("worker failed");
    expect(port.terminations).toBe(1);
  });

  it("rejects with the clone error and ends the worker once, and a later abort ends nothing again", async () => {
    const port = new FakePort();
    port.postError = new DOMException("could not be cloned", "DataCloneError");
    const controller = new AbortController();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, controller.signal);
    await expect(run).rejects.toMatchObject({ name: "DataCloneError" });
    controller.abort();
    expect(port.terminations).toBe(1);
  });

  it("rejects when a message cannot be read, and ends the worker once", async () => {
    const port = new FakePort();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, new AbortController().signal);
    port.onmessageerror?.({} as MessageEvent);
    await expect(run).rejects.toThrow("could not be read");
    expect(port.terminations).toBe(1);
  });

  it("rejects an unexpected reply, and ends the worker once", async () => {
    const port = new FakePort();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, new AbortController().signal);
    port.onmessage?.({ data: "hello" } as MessageEvent);
    await expect(run).rejects.toThrow("unexpected reply");
    expect(port.terminations).toBe(1);
  });

  it("removes the abort listener once the answer has come back", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const added = vi.spyOn(controller.signal, "addEventListener");
    const removed = vi.spyOn(controller.signal, "removeEventListener");
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, controller.signal);
    port.onmessage?.({ data: { answer: "three" } } as MessageEvent);
    await run;
    controller.abort();
    // The listener the run added is the one it removed: removing another would leave it attached.
    const listener = added.mock.calls.find(([type]) => type === "abort")?.[1];
    expect(listener).toBeDefined();
    expect(removed).toHaveBeenCalledWith("abort", listener);
    expect(port.terminations).toBe(1);
  });

  it("removes the abort listener once the worker has failed", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const added = vi.spyOn(controller.signal, "addEventListener");
    const removed = vi.spyOn(controller.signal, "removeEventListener");
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, controller.signal);
    port.onerror?.({ message: "boom" } as ErrorEvent);
    await run.catch(() => undefined);
    controller.abort();
    // The listener the run added is the one it removed: removing another would leave it attached.
    const listener = added.mock.calls.find(([type]) => type === "abort")?.[1];
    expect(listener).toBeDefined();
    expect(removed).toHaveBeenCalledWith("abort", listener);
    expect(port.terminations).toBe(1);
  });

  it("ends the worker and rejects with an AbortError on abort, and a late answer changes nothing", async () => {
    const port = new FakePort();
    const controller = new AbortController();
    const run = runInWorker<Ask, string>(() => port, { n: 3 }, controller.signal);
    controller.abort();
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    port.onmessage?.({ data: { answer: "late" } } as MessageEvent);
    expect(port.terminations).toBe(1);
  });

  it("makes no worker for a signal that has already aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    let made = 0;
    const run = runInWorker<Ask, string>(
      () => {
        made += 1;
        return new FakePort();
      },
      { n: 3 },
      controller.signal,
    );
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    expect(made).toBe(0);
  });
});
