import { useCallback, useEffect, useRef, useState } from "react";

import type { Decoded, Dropped, KnownIds } from "@/lib/state/url";

/**
 * A burst of changes (dragging a slider writes dozens of times) is written once, after this many
 * milliseconds without a change. Safari refuses more than 100 history writes in 30 seconds.
 */
const WRITE_DELAY_MS = 150;

export interface LinkState<S> {
  /** The state in the address when the page opened or the address changed from outside. */
  readonly initial: S;
  readonly dropped: readonly Dropped[];
  /** Changes when the address was changed from outside (Back, Forward, a link to this page), never by `write`. Use it as a React key. */
  readonly epoch: number;
  /** Writes the state into the address without a new history entry. */
  write(state: S): void;
}

/** The address as a channel sees it: a path, a query without its `?`, and a hash. */
export interface LinkEnv {
  pathname(): string;
  query(): string;
  hash(): string;
  /** Replaces the address without a new history entry, keeping Next's own history state. */
  replace(address: string): void;
}

/** Channels that hold a state not yet written, so `flushLink` can reach each of them. */
const waiting = new Set<LinkChannel>();

/** Writes any state still waiting for its quiet time. The share button calls it before it copies the address. */
export function flushLink(): void {
  for (const channel of [...waiting]) channel.flush();
}

/** "/parts/frame/" and "/parts/frame" are one page. The root "/" keeps its slash. */
function withoutSlash(path: string): string {
  return path.length > 1 && path.endsWith("/") ? path.slice(0, -1) : path;
}

/** The address for a query text, keeping the page's path and hash. Empty text leaves no `?`. */
export function linkAddress(
  location: { readonly pathname: string; readonly hash: string },
  text: string,
): string {
  const query = text === "" ? "" : `?${text}`;
  return `${location.pathname}${query}${location.hash}`;
}

/**
 * One page's link to its address. It holds the newest state until the changes stop, writes it only
 * to the page it was made on, and remembers the address it last read or wrote, so that only a real
 * change from outside (not a hash move, not its own write) counts as one.
 */
export class LinkChannel {
  private readonly env: LinkEnv;
  private readonly delayMs: number;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private pending: string | null = null;
  /** The page this channel was made on: a state is only ever written to this path. */
  private readonly pagePath: string;
  private lastPath: string;
  private lastQuery: string;

  constructor(env: LinkEnv, delayMs = WRITE_DELAY_MS) {
    this.env = env;
    this.delayMs = delayMs;
    this.pagePath = env.pathname();
    this.lastPath = this.pagePath;
    this.lastQuery = env.query();
  }

  /** Holds `text` and restarts the wait: only the last text in a burst is written. */
  schedule(text: string): void {
    this.pending = text;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flush(), this.delayMs);
    waiting.add(this);
  }

  /** Writes the waiting text now, if there is one and the reader is still on the page it was made on. */
  flush(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
    waiting.delete(this);
    const text = this.pending;
    if (text === null) return;
    this.pending = null;
    // Another page's address must never get this page's state. A host may add or drop the
    // trailing slash, which is the same page, so the slash is ignored in the comparison.
    if (withoutSlash(this.env.pathname()) !== withoutSlash(this.pagePath)) return;
    this.env.replace(linkAddress({ pathname: this.pagePath, hash: this.env.hash() }, text));
    this.remember();
  }

  /** Drops the waiting text; nothing is written. */
  cancel(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
    this.pending = null;
    waiting.delete(this);
  }

  /**
   * Whether the address changed from outside since the last read or write: a new path or a new
   * query. A move of the hash alone does not count, and keeps the waiting state. A real change
   * drops it, because it belongs to the address the reader has just left.
   */
  changedFromOutside(): boolean {
    if (this.env.pathname() === this.lastPath && this.env.query() === this.lastQuery) return false;
    this.cancel();
    this.remember();
    return true;
  }

  private remember(): void {
    this.lastPath = this.env.pathname();
    this.lastQuery = this.env.query();
  }
}

/** Listeners told when the page moves to another address by a push (a link to this page). */
const searchListeners = new Set<() => void>();
/** Undoes the push wrap while at least one listener is left to need it. */
let unwrapPush: (() => void) | null = null;

/** Tells every listening page to check its address, after the router has moved to a new one. */
export function reportSearchChange(): void {
  for (const listener of [...searchListeners]) listener();
}

/**
 * Wraps `history.pushState`, the call the router makes to move to another address, so a listener
 * hears of the move after the address has changed. Returns the function that puts it back.
 * Next's router does not change `useSearchParams` for a link to the page it is already on, so the
 * hook cannot see that move any other way.
 */
function wrapPushState(): () => void {
  const push = window.history.pushState;
  window.history.pushState = function pushWithReport(this: History, ...args) {
    const result = push.apply(this, args);
    // Reported after the push returns: the router calls pushState during React's insertion phase,
    // where a state update is not allowed. Listeners that left by then are not told.
    queueMicrotask(reportSearchChange);
    return result;
  };
  return () => {
    window.history.pushState = push;
  };
}

/** Listens for `reportSearchChange`. Returns the function that stops listening. */
export function subscribeSearchChanges(listener: () => void): () => void {
  if (searchListeners.size === 0 && typeof window !== "undefined") unwrapPush = wrapPushState();
  searchListeners.add(listener);
  return () => {
    searchListeners.delete(listener);
    if (searchListeners.size === 0) {
      unwrapPush?.();
      unwrapPush = null;
    }
  };
}

/** Whether a click landed on a link: a link navigates, so the waiting state must be written first. */
function isLinkClick(event: Event): boolean {
  const target = event.target as { closest?: (selector: string) => unknown } | null;
  return typeof target?.closest === "function" && target.closest("a[href]") !== null;
}

export interface LinkSources {
  /** Carries `popstate` (Back, Forward, a hash move) and `pagehide`. */
  readonly window: EventTarget;
  /** Clicks on links are caught here, in the capture phase, before the router moves the page. */
  readonly document: EventTarget;
  readonly searchChanges: (listener: () => void) => () => void;
}

/**
 * Wires a channel to the page's events. Returns the function that detaches them; detaching also
 * writes the waiting state, so leaving the page does not lose the last change. `onOutside` runs
 * when the address changed from outside.
 */
export function attachLinkEvents(
  channel: LinkChannel,
  sources: LinkSources,
  onOutside: () => void,
): () => void {
  const check = (): void => {
    if (channel.changedFromOutside()) onOutside();
  };
  const onClick = (event: Event): void => {
    if (isLinkClick(event)) channel.flush();
  };
  const onPageHide = (): void => channel.flush();
  sources.window.addEventListener("popstate", check);
  sources.window.addEventListener("pagehide", onPageHide);
  sources.document.addEventListener("click", onClick, true);
  const unsubscribe = sources.searchChanges(check);
  return () => {
    sources.window.removeEventListener("popstate", check);
    sources.window.removeEventListener("pagehide", onPageHide);
    sources.document.removeEventListener("click", onClick, true);
    unsubscribe();
    channel.flush();
  };
}

/** The address of the page in the browser. On the server there is none, so the empty state is read. */
const browserEnv: LinkEnv = {
  pathname: () => (typeof window === "undefined" ? "" : window.location.pathname),
  query: () => (typeof window === "undefined" ? "" : window.location.search.replace(/^\?/, "")),
  hash: () => (typeof window === "undefined" ? "" : window.location.hash),
  replace: (address) => window.history.replaceState(window.history.state, "", address),
};

/** Decodes the query of the address now. On the server there is no address, so the empty state is read. */
function readAddress<S>(
  decode: (text: string, known: KnownIds) => Decoded<S>,
  known: KnownIds,
): Decoded<S> {
  const search = typeof window === "undefined" ? "" : window.location.search;
  return decode(search, known);
}

/**
 * The state a tool keeps in its address. Read once when the page opens and again when the address
 * changes from outside (Back, Forward, a link to this page); written without a new history entry.
 * Use it below a component that already has its data, so the first read happens on the client.
 */
export function useLinkState<S>(
  decode: (text: string, known: KnownIds) => Decoded<S>,
  encode: (state: S) => string,
  known: KnownIds,
): LinkState<S> {
  const [channel] = useState(() => new LinkChannel(browserEnv));
  const [opened, setOpened] = useState<Decoded<S>>(() => readAddress(decode, known));
  const [epoch, setEpoch] = useState(0);
  const encodeRef = useRef(encode);
  const decodeRef = useRef(decode);
  const knownRef = useRef(known);

  useEffect(() => {
    encodeRef.current = encode;
    decodeRef.current = decode;
    knownRef.current = known;
  });

  useEffect(
    () =>
      attachLinkEvents(
        channel,
        { window, document, searchChanges: subscribeSearchChanges },
        () => {
          setOpened(readAddress(decodeRef.current, knownRef.current));
          setEpoch((n) => n + 1);
        },
      ),
    [channel],
  );

  const write = useCallback(
    (state: S): void => channel.schedule(encodeRef.current(state)),
    [channel],
  );

  return { initial: opened.state, dropped: opened.dropped, epoch, write };
}
