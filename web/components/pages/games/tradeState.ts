import type { Placement } from "@/components/board";
import { samePlacement } from "@/components/pages/games/placement";
import { orderByPosition } from "@/components/pages/games/lineup";
import { pageNames, sharedLinkSentence } from "@/components/pages/games/words";
import { cityName } from "@/components/ui/teamCity";
import type { TradeSide } from "@/components/pages/games/tradeBoard";
import type { PlayersFile, Player, Position, Slot, Team, TeamsFile } from "@/lib/data/types";
import type { PickerPlayer } from "@/components/ui/PlayerPicker";
import { playerDetail, sharedNames } from "@/components/ui/playerDetail";
import { type SharedPlayer, pageRosters } from "@/lib/state/pairRosters";
import type { Dropped, TradeState } from "@/lib/state/url";
import { type TradeRosters, minutesAfterTrade } from "@/lib/state/tradeMinutes";

/** The files the trade lab needs besides its own state. */
export interface TradeLoaded {
  readonly teams: TeamsFile;
  readonly players: PlayersFile;
}

/** The trade and the boards' placement. The placement is the page's record of where each player stands. */
export interface TradeView {
  readonly trade: TradeState;
  readonly layout: Placement;
}

/** A slider's change that is still going on: whose minutes it moves, and the view it began from. */
export interface OpenChange {
  readonly playerId: number;
  readonly from: TradeView;
}

/**
 * Every state the page has been in, with the current one. Undo steps back through `past`. While a
 * slider moves, `now` shows its value and `open` holds the start; any other change first makes it one
 * step of `past` (see `settleMinutes`), so no change is lost or stored out of order.
 */
export interface TradeHistory {
  readonly past: readonly TradeView[];
  readonly now: TradeView;
  readonly open: OpenChange | null;
}

/** The rosters a trade shows, and the players on both teams of the pair (each counts for one only). */
export interface TradeRostersView extends TradeRosters {
  readonly shared: readonly SharedPlayer[];
}

const EMPTY_FLOOR: (number | null)[] = [null, null, null, null, null];

function teamOf(loaded: TradeLoaded, id: number | null): Team | undefined {
  return id === null ? undefined : loaded.teams.teams.find((t) => t.id === id);
}

function positionsOf(loaded: TradeLoaded): Map<number, Position | null> {
  return new Map(loaded.players.players.map((p) => [p.id, p.pos] as const));
}

/** The rosters a trade shows. Two chosen teams are paired, so a player on both stands with the later one. */
export function rostersOf(loaded: TradeLoaded, trade: TradeState): TradeRostersView {
  const page = pageRosters(loaded.teams, loaded.players.players, trade.a, trade.b);
  return { a: page.first, b: page.second, shared: page.shared };
}

/** One team's board: its players who are at home, the five with the most minutes on the floor. */
function boardOf(
  roster: readonly Slot[] | null,
  out: readonly number[],
  positions: ReadonlyMap<number, Position | null>,
): { floor: (number | null)[]; bench: number[] } {
  if (roster === null) return { floor: [...EMPTY_FLOOR], bench: [] };
  const home = roster
    .filter((s) => !out.includes(s.playerId))
    .sort((a, b) => b.minutes - a.minutes);
  const floor = orderByPosition(
    home.slice(0, 5).map((s) => ({ id: s.playerId, pos: positions.get(s.playerId) ?? null })),
  );
  return { floor, bench: home.slice(5).map((s) => s.playerId) };
}

/** The placement a trade starts from: each team's players at home, and the lane holding the outgoing players. */
export function layoutFor(trade: TradeState, loaded: TradeLoaded): Placement {
  const positions = positionsOf(loaded);
  const rosters = rostersOf(loaded, trade);
  const a = boardOf(rosters.a, trade.aOut, positions);
  const b = boardOf(rosters.b, trade.bOut, positions);
  return {
    "a-floor": a.floor,
    "a-bench": a.bench,
    "to-b": [...trade.aOut],
    "to-a": [...trade.bOut],
    "b-floor": b.floor,
    "b-bench": b.bench,
  };
}

/** The players on each team after the trade: its own, less those who left, plus those who came. */
function rostersAfter(loaded: TradeLoaded, trade: TradeState): Set<number> {
  const rosters = rostersOf(loaded, trade);
  const a = rosters.a?.map((s) => s.playerId) ?? [];
  const b = rosters.b?.map((s) => s.playerId) ?? [];
  const onA = [...a.filter((id) => !trade.aOut.includes(id)), ...trade.bOut];
  const onB = [...b.filter((id) => !trade.bOut.includes(id)), ...trade.aOut];
  return new Set([...onA, ...onB]);
}

/** Manual minutes only for players who are still on a team; the others are forgotten. */
function pruned(loaded: TradeLoaded, trade: TradeState): TradeState {
  const on = rostersAfter(loaded, trade);
  return { ...trade, minutes: trade.minutes.filter((s) => on.has(s.playerId)) };
}

function sameView(a: TradeView, b: TradeView): boolean {
  return (
    samePlacement(a.layout, b.layout) &&
    JSON.stringify(a.trade) === JSON.stringify(b.trade)
  );
}

/**
 * Ends the open slider change, if there is one: the view it began from is one undo step. A change
 * that came back to where it began adds no step.
 */
export function settleMinutes(history: TradeHistory): TradeHistory {
  const { past, now, open } = history;
  if (open === null) return history;
  return { past: sameView(open.from, now) ? past : [...past, open.from], now, open: null };
}

function pushed(history: TradeHistory, view: TradeView): TradeHistory {
  const settled = settleMinutes(history);
  if (sameView(settled.now, view)) return settled;
  return { past: [...settled.past, settled.now], now: view, open: null };
}

/** Where the lab opens: the link's trade with its boards, and the parts of the link that were left out. */
export interface TradeStart {
  readonly history: TradeHistory;
  readonly dropped: Dropped[];
}

export const NEEDS_BOTH_TEAMS_TEXT = "Players can be sent once both teams are chosen, so the players the link sent were left out.";

function playerNameOf(loaded: TradeLoaded, id: number): string {
  return loaded.players.players.find((p) => p.id === id)?.name ?? `Player ${id}`;
}

/**
 * The players a link sends from one team. Only players on that team's roster may go, and only when
 * both teams are chosen; the rest are listed as left out, each with a sentence of its own. A player
 * who counts for the other team of the pair is named with that team.
 */
function sentFrom(
  loaded: TradeLoaded,
  teamId: number | null,
  roster: readonly Slot[] | null,
  sent: readonly number[],
  shared: readonly SharedPlayer[],
  labelOf: (id: number) => string,
  bothChosen: boolean,
  dropped: Dropped[],
): number[] {
  const team = teamOf(loaded, teamId);
  if (team === undefined || roster === null || !bothChosen) return [];
  const onTeam = new Set(roster.map((s) => s.playerId));
  const kept: number[] = [];
  for (const id of sent) {
    if (onTeam.has(id)) {
      kept.push(id);
      continue;
    }
    const name = playerNameOf(loaded, id);
    const moved = shared.find((s) => s.playerId === id);
    const text =
      moved === undefined
        ? `${name} is not on the ${cityName(team)} team, so that part of the link was left out.`
        : sharedLinkSentence(name, labelOf(moved.keptBy));
    dropped.push({ text, playerId: null });
  }
  return kept;
}

/** Where the lab opens: the link's trade, with the boards laid out from it. */
export function startTrade(decoded: TradeState, loaded: TradeLoaded): TradeStart {
  const dropped: Dropped[] = [];
  const teamA = teamOf(loaded, decoded.a);
  const teamB = teamOf(loaded, decoded.b);
  const bothChosen = teamA !== undefined && teamB !== undefined;
  // One sentence for the whole link, however many players it sent from either side.
  if (!bothChosen && decoded.aOut.length + decoded.bOut.length > 0) {
    dropped.push({ text: NEEDS_BOTH_TEAMS_TEXT, playerId: null });
  }
  const rosters = rostersOf(loaded, decoded);
  const [aLabel, bLabel] = pageNames(teamA ?? null, teamB ?? null);
  const labelOf = (id: number): string => (id === decoded.a ? aLabel : bLabel);
  const aOut = sentFrom(loaded, decoded.a, rosters.a, decoded.aOut, rosters.shared, labelOf, bothChosen, dropped);
  const bOut = sentFrom(loaded, decoded.b, rosters.b, decoded.bOut, rosters.shared, labelOf, bothChosen, dropped);
  const trade = pruned(loaded, { ...decoded, aOut, bOut });
  return { history: { past: [], now: { trade, layout: layoutFor(trade, loaded) }, open: null }, dropped };
}

/** Chooses a team for one side. A new team starts a new trade, so the outgoing players and the minutes go. */
export function chooseTeam(
  history: TradeHistory,
  side: TradeSide,
  teamId: number,
  loaded: TradeLoaded,
): TradeHistory {
  const trade: TradeState = {
    a: side === "a" ? teamId : history.now.trade.a,
    b: side === "b" ? teamId : history.now.trade.b,
    aOut: [],
    bOut: [],
    minutes: [],
  };
  return pushed(history, { trade, layout: layoutFor(trade, loaded) });
}

/** The zones of each team, a lane tray counting for the team its players are going to. */
const SIDE_OF_ZONE: Readonly<Record<string, TradeSide>> = {
  "a-floor": "a",
  "a-bench": "a",
  "to-a": "a",
  "b-floor": "b",
  "b-bench": "b",
  "to-b": "b",
};

/** The side a player is on in a placement, or undefined when the placement does not show that player. */
function sideIn(layout: Placement, playerId: number): TradeSide | undefined {
  const zone = Object.keys(SIDE_OF_ZONE).find((z) => layout[z]?.includes(playerId));
  return zone === undefined ? undefined : SIDE_OF_ZONE[zone];
}

/**
 * Records the boards' placement after a move: the lane trays say who leaves each team. A player who
 * changes side loses the minutes set by hand: the setting was made for
 * the side that player left, so returning plays the engine minutes again.
 */
export function commitLayout(history: TradeHistory, layout: Placement, loaded: TradeLoaded): TradeHistory {
  const before = history.now.layout;
  const trade = pruned(loaded, {
    ...history.now.trade,
    aOut: (layout["to-b"] ?? []).filter((id): id is number => id !== null),
    bOut: (layout["to-a"] ?? []).filter((id): id is number => id !== null),
    minutes: history.now.trade.minutes.filter(
      (s) => sideIn(before, s.playerId) === sideIn(layout, s.playerId),
    ),
  });
  return pushed(history, { trade, layout });
}

/** Whether there is a change to take back; a slider's change counts while it is still open. */
export function canUndo(history: TradeHistory): boolean {
  return settleMinutes(history).past.length > 0;
}

/** Steps back to the state before the last change. Nothing happens before the first change. */
export function undoTrade(history: TradeHistory): TradeHistory {
  const settled = settleMinutes(history);
  const previous = settled.past[settled.past.length - 1];
  if (previous === undefined) return settled;
  return { past: settled.past.slice(0, -1), now: previous, open: null };
}

/** Empties the lane and the manual minutes. The teams stay. */
export function clearTrade(history: TradeHistory, loaded: TradeLoaded): TradeHistory {
  const trade: TradeState = { ...history.now.trade, aOut: [], bOut: [], minutes: [] };
  return pushed(history, { trade, layout: layoutFor(trade, loaded) });
}

/** The view with one player's minutes set by hand. Tenths are kept, so a slider never makes a fraction the engine cannot hold. */
function viewWithMinute(view: TradeView, playerId: number, minutes: number): TradeView {
  const tenths = Math.round(minutes * 10) / 10;
  const rest = view.trade.minutes.filter((s) => s.playerId !== playerId);
  return { trade: { ...view.trade, minutes: [...rest, { playerId, minutes: tenths }] }, layout: view.layout };
}

/**
 * Moves a slider. The first move opens a change, and later moves of the same player are worked out
 * from its start, so many ticks are one undo step and a move back to the start value is no change.
 * Another player's slider ends the open change and starts its own.
 */
export function moveMinute(history: TradeHistory, playerId: number, minutes: number, loaded: TradeLoaded): TradeHistory {
  const before = history.open?.playerId === playerId ? history : settleMinutes(history);
  const from = before.open?.from ?? before.now;
  const unchanged = Math.round(minutes * 10) === Math.round((minutesIn(from, playerId, loaded) ?? NaN) * 10);
  return {
    past: before.past,
    now: unchanged ? from : viewWithMinute(from, playerId, minutes),
    open: { playerId, from },
  };
}

/** The minutes a view gives a player, or undefined when the player is on neither team. */
function minutesIn(view: TradeView, playerId: number, loaded: TradeLoaded): number | undefined {
  const side = sideIn(view.layout, playerId);
  if (side === undefined) return undefined;
  return minutesAfterTrade(rostersOf(loaded, view.trade), view.trade, side).find((s) => s.playerId === playerId)?.minutes;
}

/** Clears every manual minute. */
export function resetMinutes(history: TradeHistory): TradeHistory {
  const trade = { ...history.now.trade, minutes: [] };
  return pushed(history, { trade, layout: history.now.layout });
}

/**
 * The players of one team the picker lists: those on its floor or bench in the layout. A name two
 * listed players share gets the "no position listed" wording, so the two rows read differently.
 */
export function tradePickerPlayers(
  roster: readonly { readonly playerId: number }[],
  atHome: readonly (number | null)[],
  players: readonly Player[],
  nameOf: (id: number) => string,
): PickerPlayer[] {
  const shared = sharedNames(players);
  return roster
    .filter((s) => atHome.includes(s.playerId))
    .map((s) => {
      const player = players.find((p) => p.id === s.playerId);
      return {
        id: s.playerId,
        name: nameOf(s.playerId),
        detail: player === undefined ? "no position" : playerDetail(player, shared.has(player.name)),
      };
    });
}
