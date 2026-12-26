"use client";

import type { ReactNode } from "react";

import { LoadState } from "@/components/ui/LoadState";
import type { DataError } from "@/lib/data/load";
import { useData } from "@/lib/data/useData";

export interface WithDataProps<T> {
  /** Loads the files the page needs. */
  readonly load: () => Promise<T>;
  /** Changes when the request changes, so a new request runs. */
  readonly loadKey: string;
  readonly children: (data: T) => ReactNode;
  /** Keeps the space the page will fill while the files load or fail. */
  readonly minHeight?: number;
}

// The title already says the data did not load; the line only says what to do.
const NETWORK_TEXT = "Check your connection and try again.";
const OTHER_TEXT = "The data on this site could not be read. Try again, or come back later.";

/** The sentence for a failed load: a dead connection is named, anything else is about the data. */
export function dataErrorText(error: DataError): string {
  return error.kind === "network" ? NETWORK_TEXT : OTHER_TEXT;
}

/** Shows the page's files when they have loaded; until then, or when they fail, shows the state and Retry. */
export function WithData<T>({ load, loadKey, children, minHeight }: WithDataProps<T>) {
  const state = useData(load, loadKey);
  if (state.status === "loading") {
    return (
      <LoadState
        state="loading"
        title="Loading the data"
        text="Getting the files for this page."
        minHeight={minHeight}
        plain
      />
    );
  }
  if (state.status === "error") {
    return (
      <LoadState
        state="error"
        title="The data did not load"
        text={dataErrorText(state.error)}
        onRetry={state.retry}
        minHeight={minHeight}
        plain
      />
    );
  }
  return <>{children(state.data)}</>;
}
