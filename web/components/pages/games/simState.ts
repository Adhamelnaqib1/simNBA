import type { Placement } from "@/components/board";
import type { FirstVisit } from "@/components/pages/games/firstVisit";
import { type SideLayout, type SimSide, minutesAfterMove, simLayout } from "@/components/pages/games/simBoard";
import { pageNames, sharedLinkSentence, type TeamPlace } from "@/components/pages/games/words";
import type { PlayersFile, Position, Slot, Team, TeamsFile } from "@/lib/data/types";
import { removeSlot } from "@/lib/state/minutes";
import { type SharedPlayer, dropShared, pageRosters } from "@/lib/state/pairRosters";
import { ALREADY_PLACED_TEXT, type Dropped, type SideState, type SimState, summarise } from "@/lib/state/url";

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

/**
 * Where the page starts: its state, the games it plays at once (only for a link with both teams),
 * and what the link asked for that could not be used.
 */
export interface SimStart {
  readonly page: SimPage;
  readonly played: SimState | null;
  readonly dropped: Dropped[];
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

/** The rosters of both sides for a pair of teams: a shared player stands with the later team only. */
function sidesOf(
  loaded: SimLoaded,
  home: number | null,
  away: number | null,
): { home: readonly Slot[] | null; away: readonly Slot[] | null; shared: readonly SharedPlayer[] } {
  const page = pageRosters(loaded.teams, loaded.players.players, home, away);
  return { home: page.first, away: page.second, shared: page.shared };
}

/**
 * A side's state for a team: its roster when no minutes came from the link. The link's minutes are
 * kept, without any shared player the team does not keep.
 */
function sideFor(
  teamId: number | null,
  linked: SideState,
  roster: readonly Slot[] | null,
  shared: readonly SharedPlayer[],
): SideState {
  if (teamId === null || roster === null) return { team: null, season: null, slots: [] };
  const slots: Slot[] =
    linked.slots.length > 0 ? dropShared(linked.slots, shared, teamId) : roster.map((s) => ({ ...s }));
  return { team: teamId, season: null, slots };
}

const SAME_TEAM_NOTE = "The link named one team on both sides, so the away side was left out.";

/** The teams a start uses, and whether the link named both of them. */
interface PickedTeams {
  readonly home: number | null;
  readonly away: number | null;
  readonly linkedBoth: boolean;
  readonly dropped: Dropped[];
}

/**
 * Picks the two teams. A side the link leaves out takes its first-visit team; when that team is the
 * other side's team, it takes the other first-visit team instead. One team on both sides is never
 * played: the link keeps home and drops away.
 */
function pickTeams(decoded: SimState, defaults: FirstVisit | null): PickedTeams {
  const dropped: Dropped[] = [];
  const linkedHome = decoded.home.team;
  let linkedAway = decoded.away.team;
  if (linkedHome !== null && linkedHome === linkedAway) {
    linkedAway = null;
    dropped.push({ text: SAME_TEAM_NOTE, playerId: null });
  }
  let home = linkedHome ?? defaults?.homeId ?? null;
  let away = linkedAway ?? defaults?.awayId ?? null;
  if (home !== null && home === away) {
    if (linkedHome === null) home = defaults?.awayId ?? null;
    else away = defaults?.homeId ?? null;
  }
  return { home, away, linkedBoth: linkedHome !== null && linkedAway !== null, dropped };
}

/** A side's minutes from the link, only when the link's team is the team the side ends with. */
function linkedSideFor(teamId: number | null, linked: SideState): SideState {
  return linked.team === teamId ? linked : { team: null, season: null, slots: [] };
}

/**
 * The sentences for the link's players that a shared player takes off a side: each one says the team
 * the player counts for. Both sides are in the link's order, so the home side's sentences come first.
 */
function sharedDrops(
  loaded: SimLoaded,
  side: SideState,
  shared: readonly SharedPlayer[],
  labelOf: (teamId: number) => string,
): Dropped[] {
  if (side.team === null) return [];
  const teamId = side.team;
  const nameOf = (id: number): string => loaded.players.players.find((p) => p.id === id)?.name ?? `Player ${id}`;
  return side.slots.flatMap((s) => {
    const moved = shared.find((x) => x.playerId === s.playerId && x.keptBy !== teamId);
    if (moved === undefined) return [];
    return [{ text: sharedLinkSentence(nameOf(s.playerId), labelOf(moved.keptBy)), playerId: null }];
  });
}

/** The label of each of the two chosen teams, as the page names them. */
function labelsOf(loaded: SimLoaded, home: number | null, away: number | null): (teamId: number) => string {
  const place = (id: number | null): TeamPlace | null => teamById(loaded.teams, id) ?? null;
  const [homeLabel, awayLabel] = pageNames(place(home), place(away));
  return (teamId: number): string => (teamId === home ? homeLabel : awayLabel);
}

/** The slots without these players; the others take the minutes, so the side keeps its total. */
function without(slots: readonly Slot[], ids: readonly number[]): Slot[] {
  return ids.reduce<Slot[]>((left, id) => removeSlot(left, id).slots, [...slots]);
}

/**
 * The away side beside a home side that is already settled. A player on both sides leaves away. The
 * link's minutes are settled first, so a list with nobody left in it gives the team its roster; that
 * roster can hold a home player of the link too, so it is settled the same way.
 */
function awayBeside(
  home: SideState,
  teamId: number | null,
  linked: SideState,
  roster: readonly Slot[] | null,
  shared: readonly SharedPlayer[],
): { side: SideState; dropped: Dropped[] } {
  const atHome = new Set(home.slots.map((s) => s.playerId));
  const alsoHome = (slots: readonly Slot[]): number[] => slots.map((s) => s.playerId).filter((id) => atHome.has(id));
  const counted = teamId === null ? [] : dropShared(linked.slots, shared, teamId);
  const fromLink = alsoHome(counted);
  const side = sideFor(teamId, { ...linked, slots: without(counted, fromLink) }, roster, shared);
  const fromRoster = alsoHome(side.slots);
  const gone = new Set([...fromLink, ...fromRoster]);
  return {
    side: { ...side, slots: without(side.slots, fromRoster) },
    dropped: summarise([...gone].map((playerId) => ({ text: ALREADY_PLACED_TEXT, playerId }))),
  };
}

/**
 * Where the page starts. A team the link does not name is a first-visit team. A link naming both
 * teams plays at once; any other start waits for the Play button. A player on both sides ends on
 * one: a player both teams share leaves the earlier team, any other player leaves away.
 */
export function startSim(decoded: SimState, loaded: SimLoaded, defaults: FirstVisit | null): SimStart {
  const positions = positionsOf(loaded.players);
  const picked = pickTeams(decoded, defaults);
  const rosters = sidesOf(loaded, picked.home, picked.away);
  const linkedHome = linkedSideFor(picked.home, decoded.home);
  const linkedAway = linkedSideFor(picked.away, decoded.away);
  const home = sideFor(picked.home, linkedHome, rosters.home, rosters.shared);
  const away = awayBeside(home, picked.away, linkedAway, rosters.away, rosters.shared);
  const state: SimState = { home, away: away.side, seed: decoded.seed };
  const labelOf = labelsOf(loaded, picked.home, picked.away);
  const sharedDropped = [
    ...sharedDrops(loaded, linkedHome, rosters.shared, labelOf),
    ...sharedDrops(loaded, linkedAway, rosters.shared, labelOf),
  ];
  return {
    page: { state, placement: placementOf(state, positions) },
    played: picked.linkedBoth ? state : null,
    dropped: [...picked.dropped, ...sharedDropped, ...away.dropped],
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

/** The zones of one side, laid out from its state. */
function zonesOf(side: SimSide, state: SideState, positions: ReadonlyMap<number, Position | null>): Placement {
  const layout = layoutOf(state, positions);
  return { [`${side}-floor`]: [...layout.floor], [`${side}-bench`]: [...layout.bench] };
}

/**
 * The page after one side is given another team. The rosters are worked out again for the new pair.
 * The other side keeps its minutes and its boards, unless the new pair changes which of its players
 * are shared: then it is laid out again from its roster.
 */
export function withTeam(page: SimPage, side: SimSide, teamId: number, loaded: SimLoaded): SimPage {
  const positions = positionsOf(loaded.players);
  const other: SimSide = side === "home" ? "away" : "home";
  const before = sidesOf(loaded, page.state.home.team, page.state.away.team);
  const homeTeam = side === "home" ? teamId : page.state.home.team;
  const awayTeam = side === "away" ? teamId : page.state.away.team;
  const after = sidesOf(loaded, homeTeam, awayTeam);
  const rosters = { home: after.home, away: after.away };
  const chosen = sideFor(teamId, { team: null, season: null, slots: [] }, rosters[side], after.shared);
  const otherTeam = other === "home" ? homeTeam : awayTeam;
  // A kept side that holds a player of the chosen side would stand on both sides, so it is laid out again.
  const clash = page.state[other].slots.some((s) => chosen.slots.some((c) => c.playerId === s.playerId));
  const sharingKept = !clash && JSON.stringify(before.shared) === JSON.stringify(after.shared);
  const kept = sharingKept
    ? page.state[other]
    : sideFor(otherTeam, { team: null, season: null, slots: [] }, rosters[other], after.shared);
  const state: SimState = {
    home: side === "home" ? chosen : kept,
    away: side === "away" ? chosen : kept,
    seed: page.state.seed,
  };
  const placement: Placement = {
    ...page.placement,
    ...zonesOf(side, chosen, positions),
    ...(sharingKept ? {} : zonesOf(other, kept, positions)),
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
