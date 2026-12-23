import { useCallback, useEffect, useRef, useState } from "react";

import type { Decoded, Dropped, KnownIds } from "@/lib/state/url";

/**
 * A burst of changes (dragging a slider writes dozens of times) is written once, after this many
 * milliseconds without a change. Safari refuses more than 100 history writes in 30 seconds.
 */
const WRITE_DELAY_MS = 150;

export interface LinkState<S> {
  /** The state in the address when the page opened or the reader went back or forward. */
  readonly initial: S;
  readonly dropped: readonly Dropped[];
  /** Changes when the address was changed by the browser, never by `write`. Use it as a React key. */
  readonly epoch: number;
  /** Writes the state into the address without a new history entry. */
  write(state: S): void;
}

/** Writers that hold a state not yet written, so `flushLink` can reach each of them. */
const waiting = new Set<LinkWriter>();

/** Writes any state still waiting for its 150 ms. The share button calls it before it copies the address. */
export function flushLink(): void {
  for (const writer of [...waiting]) writer.flush();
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
 * Holds the newest state for one page and writes it once the changes stop. Pure timing, with the
 * write passed in, so the debounce is tested without a browser.
 */
export class LinkWriter {
  private readonly apply: (text: string) => void;
  private readonly delayMs: number;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private pending: string | null = null;

  constructor(apply: (text: string) => void, delayMs = WRITE_DELAY_MS) {
    this.apply = apply;
    this.delayMs = delayMs;
  }

  /** Holds `text` and restarts the wait: only the last text in a burst is written. */
  schedule(text: string): void {
    this.pending = text;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flush(), this.delayMs);
    waiting.add(this);
  }

  /** Writes the waiting text now, if there is one. */
  flush(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
    waiting.delete(this);
    const text = this.pending;
    if (text === null) return;
    this.pending = null;
    this.apply(text);
  }

  /** Drops the waiting text; nothing is written. */
  cancel(): void {
    clearTimeout(this.timer);
    this.timer = undefined;
    this.pending = null;
    waiting.delete(this);
  }
}

/** Writes the query text into the address. Next's own history state object is kept as it is. */
function applyToAddress(text: string): void {
  window.history.replaceState(window.history.state, "", linkAddress(window.location, text));
}

/** Decodes the query of the address now. On the server there is no address, so the empty state is read. */
function readAddress<S>(
  decode: (text: string, known: KnownIds) => Decoded<S>,
  known: KnownIds,
): Decoded<S> {
  const search = typeof window === "undefined" ? "" : window.location.search;
  return decode(search, known);
}

/**
 * The state a tool keeps in its address. Read once when the page opens and again on Back or
 * Forward; written without a new history entry. Use it below a component that already has its
 * data, so the first read happens on the client.
 */
export function useLinkState<S>(
  decode: (text: string, known: KnownIds) => Decoded<S>,
  encode: (state: S) => string,
  known: KnownIds,
): LinkState<S> {
  const [writer] = useState(() => new LinkWriter(applyToAddress));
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

  useEffect(() => {
    const onPopState = (): void => {
      // A write still waiting belongs to the address the reader just left.
      writer.cancel();
      setOpened(readAddress(decodeRef.current, knownRef.current));
      setEpoch((n) => n + 1);
    };
    const onPageHide = (): void => writer.flush();
    window.addEventListener("popstate", onPopState);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      window.removeEventListener("popstate", onPopState);
      window.removeEventListener("pagehide", onPageHide);
      writer.flush();
    };
  }, [writer]);

  const write = useCallback(
    (state: S): void => writer.schedule(encodeRef.current(state)),
    [writer],
  );

  return { initial: opened.state, dropped: opened.dropped, epoch, write };
}
