import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { LinkWriter, flushLink, linkAddress } from "@/lib/state/useLinkState";

describe("linkAddress", () => {
  test("keeps the path and the hash and puts the state in the query", () => {
    expect(linkAddress({ pathname: "/parts/frame/", hash: "#main" }, "t=1&s=2:48")).toBe(
      "/parts/frame/?t=1&s=2:48#main",
    );
  });

  test("an empty state leaves no question mark", () => {
    expect(linkAddress({ pathname: "/team/", hash: "" }, "")).toBe("/team/");
  });
});

describe("LinkWriter", () => {
  let applied: string[];
  let writer: LinkWriter;

  beforeEach(() => {
    vi.useFakeTimers();
    applied = [];
    writer = new LinkWriter((text) => applied.push(text));
  });

  afterEach(() => {
    writer.cancel();
    vi.useRealTimers();
  });

  test("a burst of changes is applied once, with the last state, 150 ms after the last", () => {
    writer.schedule("t=1");
    vi.advanceTimersByTime(100);
    writer.schedule("t=2");
    vi.advanceTimersByTime(100);
    writer.schedule("t=3");
    expect(applied).toEqual([]);
    vi.advanceTimersByTime(149);
    expect(applied).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(applied).toEqual(["t=3"]);
  });

  test("flush applies the waiting state at once and does nothing when none waits", () => {
    writer.schedule("t=4");
    writer.flush();
    expect(applied).toEqual(["t=4"]);
    writer.flush();
    vi.advanceTimersByTime(500);
    expect(applied).toEqual(["t=4"]);
  });

  test("cancel drops the waiting state", () => {
    writer.schedule("t=5");
    writer.cancel();
    vi.advanceTimersByTime(500);
    expect(applied).toEqual([]);
  });

  test("flushLink applies every writer that is waiting", () => {
    const other: string[] = [];
    const second = new LinkWriter((text) => other.push(text));
    writer.schedule("a=1");
    second.schedule("b=2");
    flushLink();
    expect(applied).toEqual(["a=1"]);
    expect(other).toEqual(["b=2"]);
    second.cancel();
  });
});
