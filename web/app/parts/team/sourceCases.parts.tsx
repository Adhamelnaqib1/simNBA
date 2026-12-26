"use client";

// Test pages only: the sources and the ?case= reader that the team builder and player swap test pages share.

import { useSyncExternalStore } from "react";

import type { PageSource } from "@/lib/results/source";
import type { ChangeAnswer, Outcome, TeamAnswer } from "@/lib/results/types";
import type { SwapState, TeamState } from "@/lib/state/url";

/** Wraps one question so its first call fails and later calls are the sample's, so one Retry shows the result. */
function failFirst<S, A>(ask: (state: S, signal: AbortSignal) => Promise<A>): (state: S, signal: AbortSignal) => Promise<A> {
  let asked = false;
  return (state, signal) => {
    if (!asked) {
      asked = true;
      return Promise.reject(new Error("sample engine failed once"));
    }
    return ask(state, signal);
  };
}

export function failFirstTeam(source: PageSource): PageSource {
  const team = failFirst<TeamState, Outcome<TeamAnswer>>((state, signal) => source.engine.team(state, signal));
  return { ...source, engine: { ...source.engine, team } };
}

export function failFirstSwap(source: PageSource): PageSource {
  const swap = failFirst<SwapState, Outcome<ChangeAnswer>>((state, signal) => source.engine.swap(state, signal));
  return { ...source, engine: { ...source.engine, swap } };
}

/** The first request for one season's file fails, so Retry in the team picker can be tested. */
export function failSeasonOnce(source: PageSource, season: string): PageSource {
  let asked = false;
  const loadSeason = async (name: string) => {
    if (name === season && !asked) {
      asked = true;
      throw new TypeError("Failed to fetch");
    }
    return source.data.loadSeason(name);
  };
  return { ...source, data: { ...source.data, loadSeason } };
}

/** One season's file has no team with this id, as a season the team did not play in would have. */
export function withoutTeamIn(source: PageSource, season: string, teamId: number): PageSource {
  const loadSeason = async (name: string) => {
    const file = await source.data.loadSeason(name);
    return name === season ? { ...file, teams: file.teams.filter((t) => t.id !== teamId) } : file;
  };
  return { ...source, data: { ...source.data, loadSeason } };
}

/** Every request for one season's file waits `ms`, so an answer for that season can arrive after the reader has moved on. */
export function delaySeason(source: PageSource, season: string, ms: number): PageSource {
  const loadSeason = async (name: string) => {
    if (name === season) await new Promise((resolve) => setTimeout(resolve, ms));
    return source.data.loadSeason(name);
  };
  return { ...source, data: { ...source.data, loadSeason } };
}

/** Every answer to the team question names a problem: too few players, so the page shows its problem note. */
export function withTeamProblem(source: PageSource): PageSource {
  const team = async (): Promise<Outcome<TeamAnswer>> => ({ ok: false, problem: { kind: "too_few_players", count: 3 } });
  return { ...source, engine: { ...source.engine, team } };
}

/** Every answer to the swap question names a problem, as withTeamProblem does for the team builder. */
export function withSwapProblem(source: PageSource): PageSource {
  const swap = async (): Promise<Outcome<ChangeAnswer>> => ({ ok: false, problem: { kind: "too_few_players", count: 3 } });
  return { ...source, engine: { ...source.engine, swap } };
}

// The server and the first client render use the fallback; the address is read after hydration.
const NO_LISTENERS = (): (() => void) => () => undefined;

/** The case named in ?case=, or the fallback when it names none of `cases`. */
export function useCase<C extends string>(cases: readonly C[], fallback: C): C {
  const read = (): C => {
    const text = new URLSearchParams(window.location.search).get("case");
    return cases.find((name) => name === text) ?? fallback;
  };
  return useSyncExternalStore(NO_LISTENERS, read, () => fallback);
}
