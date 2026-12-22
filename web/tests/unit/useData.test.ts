import { describe, expect, it } from "vitest";

import { DataError } from "@/lib/data/load";
import { type Settled, startLoad, stateFor } from "@/lib/data/useData";

/** A promise the test settles by hand, so the order of results is the test's choice. */
function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (cause: unknown) => void;
} {
  let resolve: (value: T) => void = () => undefined;
  let reject: (cause: unknown) => void = () => undefined;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

/** Hands out one deferred per call, in order, so each attempt can be answered separately. */
function queued<T>(count: number): { load: () => Promise<T>; cells: ReturnType<typeof deferred<T>>[] } {
  const cells = Array.from({ length: count }, () => deferred<T>());
  let next = 0;
  return {
    cells,
    load: () => {
      const cell = cells[next];
      next += 1;
      if (cell === undefined) throw new Error("the test asked for more loads than it queued");
      return cell.promise;
    },
  };
}

const noop = (): void => undefined;

describe("a result that arrives after its request was dropped is ignored", () => {
  it("ignores the result after the key changed (the request was cancelled)", async () => {
    const cell = deferred<number>();
    const reports: Settled<number>[] = [];
    const cancel = startLoad(() => cell.promise, "2010-11", 0, (s) => reports.push(s));
    cancel();
    cell.resolve(5);
    await cell.promise;
    expect(reports).toEqual([]);
  });

  it("ignores a failure that arrives after unmount", async () => {
    const cell = deferred<number>();
    const reports: Settled<number>[] = [];
    const cancel = startLoad(() => cell.promise, "", 0, (s) => reports.push(s));
    cancel();
    cell.reject(new DataError("network", "league.json", "offline"));
    await cell.promise.catch(noop);
    expect(reports).toEqual([]);
  });

  it("reports a result for the request that is still current", async () => {
    const cell = deferred<number>();
    const reports: Settled<number>[] = [];
    startLoad(() => cell.promise, "", 0, (s) => reports.push(s));
    cell.resolve(9);
    await cell.promise;
    expect(reports).toEqual([{ key: "", attempt: 0, result: { ok: true, data: 9 } }]);
  });
});

describe("retry after a failure", () => {
  it("shows the error with a retry, then a retry loads again and shows the data", async () => {
    const { load, cells } = queued<number>(2);
    const reports: Settled<number>[] = [];
    const retried: number[] = [];
    startLoad(load, "", 0, (s) => reports.push(s));
    cells[0]?.reject(new DataError("network", "league.json", "offline"));
    await cells[0]?.promise.catch(noop);

    const failed = stateFor(reports[0] ?? null, "", 0, () => retried.push(1));
    expect(failed.status).toBe("error");
    if (failed.status !== "error") throw new Error("expected an error state");
    expect(failed.error.kind).toBe("network");
    failed.retry();
    expect(retried).toEqual([1]);

    startLoad(load, "", 1, (s) => reports.push(s));
    cells[1]?.resolve(7);
    await cells[1]?.promise;
    const ready = stateFor(reports[1] ?? null, "", 1, noop);
    expect(ready).toEqual({ status: "ready", data: 7 });
  });

  it("does not show an earlier attempt's failure for the retry", () => {
    const failure: Settled<number> = {
      key: "",
      attempt: 0,
      result: { ok: false, error: new DataError("network", "league.json", "offline") },
    };
    expect(stateFor(failure, "", 1, noop)).toEqual({ status: "loading" });
  });
});

describe("a changed key", () => {
  it("is loading for the new key until the new key's own result arrives", () => {
    const earlier: Settled<number> = { key: "2010-11", attempt: 0, result: { ok: true, data: 1 } };
    expect(stateFor(earlier, "2023-24", 0, noop)).toEqual({ status: "loading" });
    expect(stateFor(earlier, "2010-11", 0, noop)).toEqual({ status: "ready", data: 1 });
  });

  it("is loading before any result has arrived", () => {
    expect(stateFor(null, "", 0, noop)).toEqual({ status: "loading" });
  });
});

describe("what a failed load reports", () => {
  it("reports a rejection that is not a DataError as invalid data", async () => {
    const cell = deferred<number>();
    const reports: Settled<number>[] = [];
    startLoad(() => cell.promise, "", 0, (s) => reports.push(s));
    cell.reject(new TypeError("a bug in a loader"));
    await cell.promise.catch(noop);
    const [report] = reports;
    expect(report?.result.ok).toBe(false);
    if (report === undefined || report.result.ok) throw new Error("expected a failure");
    expect(report.result.error.kind).toBe("invalid");
  });
});
