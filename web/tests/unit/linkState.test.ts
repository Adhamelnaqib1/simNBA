import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  LinkChannel,
  type LinkEnv,
  attachLinkEvents,
  flushLink,
  linkAddress,
  reportSearchChange,
  subscribeSearchChanges,
} from "@/lib/state/useLinkState";

/** A page's address, kept in a plain object so the channel can be tested without a browser. */
class FakePage implements LinkEnv {
  private path = "/parts/frame/";
  private text = "";
  private fragment = "";
  readonly replaced: string[] = [];

  pathname(): string {
    return this.path;
  }
  query(): string {
    return this.text;
  }
  hash(): string {
    return this.fragment;
  }
  replace(address: string): void {
    this.replaced.push(address);
    const url = new URL(address, "http://site.test");
    this.path = url.pathname;
    this.text = url.search.replace(/^\?/, "");
    this.fragment = url.hash;
  }
  /** The reader going somewhere else: a link, Back, or a hash move. */
  go(path: string, text = "", fragment = ""): void {
    this.path = path;
    this.text = text;
    this.fragment = fragment;
  }
}

/** Stands in for a DOM element: a link answers `closest("a[href]")` with itself, anything else with null. */
class FakeElement extends EventTarget {
  constructor(private readonly link: boolean) {
    super();
  }
  closest(): this | null {
    return this.link ? this : null;
  }
}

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

describe("LinkChannel", () => {
  let page: FakePage;
  let channel: LinkChannel;

  beforeEach(() => {
    vi.useFakeTimers();
    page = new FakePage();
    channel = new LinkChannel(page);
  });

  afterEach(() => {
    channel.cancel();
    vi.useRealTimers();
  });

  test("a burst of changes is written once, with the last state, 150 ms after the last", () => {
    channel.schedule("t=1");
    vi.advanceTimersByTime(100);
    channel.schedule("t=2");
    vi.advanceTimersByTime(100);
    channel.schedule("t=3");
    vi.advanceTimersByTime(149);
    expect(page.replaced).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(page.replaced).toEqual(["/parts/frame/?t=3"]);
  });

  test("a waiting state goes to the page the channel was made on, even if the page has moved since", () => {
    page.go("/parts/answers/");
    channel.schedule("t=1");
    vi.advanceTimersByTime(150);
    expect(page.replaced).toEqual([]);
  });

  test("a waiting state is written when the address only drops its trailing slash", () => {
    channel.schedule("t=5");
    page.go("/parts/frame");
    channel.flush();
    expect(page.replaced).toEqual(["/parts/frame/?t=5"]);
  });

  test("a waiting state is never written onto another page's address", () => {
    channel.schedule("t=4");
    page.go("/parts/answers/");
    channel.flush();
    vi.advanceTimersByTime(500);
    expect(page.replaced).toEqual([]);
    expect(page.pathname()).toBe("/parts/answers/");
  });

  test("a move of the hash alone is not an outside change, and keeps the waiting state", () => {
    channel.schedule("t=5");
    page.go("/parts/frame/", "", "#main");
    expect(channel.changedFromOutside()).toBe(false);
    vi.advanceTimersByTime(150);
    expect(page.replaced).toEqual(["/parts/frame/?t=5#main"]);
  });

  test("a change of query from outside is reported and drops the waiting state", () => {
    channel.schedule("t=6");
    page.go("/parts/frame/", "t=9");
    expect(channel.changedFromOutside()).toBe(true);
    vi.advanceTimersByTime(500);
    expect(page.replaced).toEqual([]);
  });

  test("the channel's own write is never an outside change", () => {
    channel.schedule("t=7");
    vi.advanceTimersByTime(150);
    expect(channel.changedFromOutside()).toBe(false);
  });

  test("flush applies the waiting state at once and does nothing when none waits", () => {
    channel.schedule("t=8");
    channel.flush();
    expect(page.replaced).toEqual(["/parts/frame/?t=8"]);
    channel.flush();
    vi.advanceTimersByTime(500);
    expect(page.replaced).toHaveLength(1);
  });

  test("cancel drops the waiting state", () => {
    channel.schedule("t=10");
    channel.cancel();
    vi.advanceTimersByTime(500);
    expect(page.replaced).toEqual([]);
  });

  test("flushLink writes every state that is waiting", () => {
    const other = new FakePage();
    const second = new LinkChannel(other);
    channel.schedule("a=1");
    second.schedule("b=2");
    flushLink();
    expect(page.replaced).toEqual(["/parts/frame/?a=1"]);
    expect(other.replaced).toEqual(["/parts/frame/?b=2"]);
    second.cancel();
  });
});

describe("attachLinkEvents", () => {
  let page: FakePage;
  let channel: LinkChannel;
  let win: EventTarget;
  let doc: FakeElement;
  let outside: ReturnType<typeof vi.fn<() => void>>;
  let detach: () => void;

  /** The router's search reports: the same listener set the hook subscribes to. */
  const searchSources = {
    window: () => win,
    document: () => doc,
    searchChanges: subscribeSearchChanges,
  };

  beforeEach(() => {
    vi.useFakeTimers();
    page = new FakePage();
    channel = new LinkChannel(page);
    win = new EventTarget();
    doc = new FakeElement(false);
    outside = vi.fn<() => void>();
    detach = attachLinkEvents(
      channel,
      { window: win, document: doc, searchChanges: searchSources.searchChanges },
      outside,
    );
  });

  afterEach(() => {
    detach();
    channel.cancel();
    vi.useRealTimers();
  });

  test("popstate from Back or Forward reports an outside change", () => {
    page.go("/parts/frame/", "t=3");
    win.dispatchEvent(new Event("popstate"));
    expect(outside).toHaveBeenCalledTimes(1);
  });

  test("popstate from a hash move is ignored, and the waiting state is kept", () => {
    channel.schedule("t=4");
    page.go("/parts/frame/", "", "#main");
    win.dispatchEvent(new Event("popstate"));
    expect(outside).not.toHaveBeenCalled();
    vi.advanceTimersByTime(150);
    expect(page.replaced).toEqual(["/parts/frame/?t=4#main"]);
  });

  test("pagehide writes the waiting state", () => {
    channel.schedule("t=5");
    win.dispatchEvent(new Event("pagehide"));
    expect(page.replaced).toEqual(["/parts/frame/?t=5"]);
  });

  test("a click on a link writes the waiting state before the page navigates", () => {
    const linkDoc = new FakeElement(true);
    const detachLink = attachLinkEvents(
      channel,
      { window: win, document: linkDoc, searchChanges: subscribeSearchChanges },
      outside,
    );
    channel.schedule("t=6");
    linkDoc.dispatchEvent(new Event("click"));
    expect(page.replaced).toEqual(["/parts/frame/?t=6"]);
    detachLink();
  });

  test("a click on a button does not write the waiting state", () => {
    channel.schedule("t=7");
    doc.dispatchEvent(new Event("click"));
    expect(page.replaced).toEqual([]);
  });

  test("leaving the page writes the waiting state", () => {
    channel.schedule("t=8");
    detach();
    expect(page.replaced).toEqual(["/parts/frame/?t=8"]);
  });

  test("a query change reported by the router is an outside change; the channel's own write is not", () => {
    page.go("/parts/frame/", "t=2");
    reportSearchChange();
    expect(outside).toHaveBeenCalledTimes(1);
    channel.schedule("t=3");
    vi.advanceTimersByTime(150);
    reportSearchChange();
    expect(outside).toHaveBeenCalledTimes(1);
  });
});

describe("subscribeSearchChanges", () => {
  let push: ReturnType<typeof vi.fn<History["pushState"]>>;
  /** Every subscription a test made, so a failing test never leaves a listener behind. */
  let stops: (() => void)[];

  const listen = (listener: () => void): (() => void) => {
    const stop = subscribeSearchChanges(listener);
    stops.push(stop);
    return stop;
  };

  beforeEach(() => {
    push = vi.fn<History["pushState"]>();
    stops = [];
    vi.stubGlobal("window", { history: { pushState: push, replaceState: vi.fn(), state: null } });
  });

  afterEach(() => {
    for (const stop of stops) stop();
    vi.unstubAllGlobals();
  });

  test("a push is reported after pushState has returned, not during it", async () => {
    const seen: boolean[] = [];
    let returned = false;
    listen(() => seen.push(returned));
    window.history.pushState(null, "", "/parts/answers/");
    returned = true;
    await Promise.resolve();
    expect(seen).toEqual([true]);
  });

  test("a push is not reported to a listener that left before the report ran", async () => {
    const listener = vi.fn<() => void>();
    const stop = listen(listener);
    window.history.pushState(null, "", "/parts/answers/");
    stop();
    await Promise.resolve();
    expect(listener).not.toHaveBeenCalled();
  });

  test("the push wrap is kept while one listener is left, and removed after the last one leaves", () => {
    const first = listen(() => undefined);
    const second = listen(() => undefined);
    expect(window.history.pushState).not.toBe(push);
    first();
    expect(window.history.pushState).not.toBe(push);
    second();
    expect(window.history.pushState).toBe(push);
  });
});
