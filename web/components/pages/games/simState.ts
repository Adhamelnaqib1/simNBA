import type { Placement } from "@/components/board";
import type { FirstVisit } from "@/components/pages/games/firstVisit";
import { type SideLayout, type SimSide, minutesAfterMove, simLayout } from "@/components/pages/games/simBoard";
import type { PlayersFile, Position, Slot, Team, TeamsFile } from "@/lib/data/types";
import type { SimState, SideState } from "@/lib/state/url";

/** The files the simulator needs besides its own state. */
export interface SimLoaded {
  readonly teams: TeamsFile;
  readonly players: PlayersFile;
}

/** The page's state: the teams and minutes, and where each player stands on the boards. */
export interface SimPage {
  readonly state: SimState;
  readonly placement: Placement;
}

/** Where the page starts: its state, and the games it plays at once (only for a link with both teams). */
export interface SimStart {
  readonly page: SimPage;
  readonly played: SimState | null;
}

export function positionsOf(players: PlayersFile): Map<number, Position | null> {
  return new Map(players.players.map((p) => [p.id, p.pos] as const));
}

function teamById(teams: TeamsFile, id: number | null): Team | undefined {
  return id === null ? undefined : teams.teams.find((t) => t.id === id);
}

const EMPTY_FLOOR: (number | null)[] = [null, null, null, null, null];

/** One side's board from its minutes. A side with no team has an empty court and no bench. */
function layoutOf(side: SideState, positions: ReadonlyMap<number, Position | null>): SideLayout {
  if (side.team === null || side.slots.length === 0) return { floor: [...EMPTY_FLOOR], bench: [] };
  return simLayout(side.slots, positions);
}

/** The placement of both sides, under the zone ids the boards use. */
export function placementOf(state: SimState, positions: ReadonlyMap<number, Position | null>): Placement {
  const home = layoutOf(state.home, positions);
  const away = layoutOf(state.away, positions);
  return {
    "home-floor": [...home.floor],
    "home-bench": [...home.bench],
    "away-floor": [...away.floor],
    "away-bench": [...away.bench],
  };
}

/** A side's state for a team: its roster when no minutes came from the link. */
function sideFor(teamId: number | null, linked: SideState, teams: TeamsFile): SideState {
  const team = teamById(teams, teamId);
  if (team === undefined) return { team: null, slots: [] };
  const slots: Slot[] = linked.slots.length > 0 ? linked.slots : team.roster.map((s) => ({ ...s }));
  return { team: team.id, slots };
}

/**
 * Where the page starts. A team the link does not name is the first-visit team. A link naming both
 * teams plays at once; any other start waits for the Play button.
 */
export function startSim(decoded: SimState, loaded: SimLoaded, defaults: FirstVisit | null): SimStart {
  const positions = positionsOf(loaded.players);
  const homeId = decoded.home.team ?? defaults?.homeId ?? null;
  const awayId = decoded.away.team ?? defaults?.awayId ?? null;
  const state: SimState = {
    home: sideFor(homeId, decoded.home, loaded.teams),
    away: sideFor(awayId, decoded.away, loaded.teams),
    seed: decoded.seed,
  };
  const linkedBoth = decoded.home.team !== null && decoded.away.team !== null;
  return {
    page: { state, placement: placementOf(state, positions) },
    played: linkedBoth ? state : null,
  };
}

/**
 * The page after the boards changed. Only a bench and a floor player of one side who change places
 * trade minutes; every other move changes none.
 */
export function withPlacement(page: SimPage, next: Placement): SimPage {
  const home = minutesAfterMove(page.placement, next, page.state.home.slots, "home");
  const away = minutesAfterMove(page.placement, next, page.state.away.slots, "away");
  return {
    state: {
      home: { ...page.state.home, slots: home },
      away: { ...page.state.away, slots: away },
      seed: page.state.seed,
    },
    placement: next,
  };
}

/** The page after one side is given another team: its roster, laid out again. */
export function withTeam(page: SimPage, side: SimSide, teamId: number, loaded: SimLoaded): SimPage {
  const positions = positionsOf(loaded.players);
  const chosen = sideFor(teamId, { team: null, slots: [] }, loaded.teams);
  const state: SimState = { ...page.state, [side]: chosen };
  const layout = layoutOf(chosen, positions);
  const placement: Placement = {
    ...page.placement,
    [`${side}-floor`]: [...layout.floor],
    [`${side}-bench`]: [...layout.bench],
  };
  return { state, placement };
}

/** Puts home where away was, and the reverse. The boards move with their teams. */
export function swapSides(page: SimPage): SimPage {
  const placement: Record<string, (number | null)[]> = {};
  for (const [key, list] of Object.entries(page.placement)) {
    const other = key.startsWith("home-") ? `away-${key.slice(5)}` : `home-${key.slice(5)}`;
    placement[other] = [...list];
  }
  return {
    state: { ...page.state, home: page.state.away, away: page.state.home },
    placement,
  };
}
