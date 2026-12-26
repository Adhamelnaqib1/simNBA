/**
 * The state of each tool, written into the query string so a result can be shared.
 *
 * Encoding is plain text: `key=value` pairs joined by `&`, ids as numbers, minutes as whole
 * tenths of a minute, slots as `id:tenths` joined by `,`. Decoding never throws. Anything unknown,
 * malformed, duplicated or out of range is left out. Each left-out part adds one plain sentence
 * and the player it names (if any) to `dropped`; equal sentences are merged and at most five
 * are reported, so a hostile link cannot flood the page. A year given without a team means
 * nothing, so it is ignored without a sentence.
 */
import { MAX_MINUTES } from "@/lib/data/load";
import type { Slot } from "@/lib/data/types";
import { teamTenths } from "@/lib/state/minutes";

export const DEFAULT_SEED = 42;
/**
 * The season a team means when its link has no year. Links from before the year was written could
 * only mean this one, so they keep their meaning.
 */
export const LINK_SEASON = "2025-26";
const MAX_FLOOR = 5;
/** The largest seed a link can carry; a seed past it is not a seed. */
export const MAX_SEED = 2 ** 31 - 1;
/** Team ids have 10 digits and player ids up to 7 in the real data (teams.json, players.json). */
const ID_TEXT = /^\d{1,10}$/;
const SEED_TEXT = /^\d{1,10}$/;
/** Whole tenths of a minute: 345 is 34.5. */
const MINUTES_TEXT = /^-?\d{1,4}$/;
const MAX_DROPPED = 5;
/** Said of a player listed twice on one side. A player may stand on both sides of the simulator. */
export const ALREADY_PLACED_TEXT = "A player is already placed, so this place was left out.";
const OVERFLOW_TEXT = "More parts of the link were left out.";
const YEAR_TEXT = `The year in the link is not in the data, so ${LINK_SEASON} was used.`;

/** The ids and seasons the data actually has. Anything else in a link is dropped. */
export interface KnownIds {
  /** Players on the team and player pages (players.json). */
  readonly players: ReadonlySet<number>;
  /** Players the era machine knows (eras/players.json), which include players from before 2007-08. */
  readonly eraPlayers: ReadonlySet<number>;
  readonly teams: ReadonlySet<number>;
  readonly seasons: ReadonlySet<string>;
}

/** One left-out part: a plain sentence, and the player it is about when that player is known. */
export interface Dropped {
  text: string;
  playerId: number | null;
}

export interface Decoded<S> {
  state: S;
  dropped: Dropped[];
}

export interface TeamState {
  team: number | null;
  /** The season the team is from; null when no team is set. */
  season: string | null;
  slots: Slot[];
  floor: number[];
}

export interface SwapState {
  team: number | null;
  slots: Slot[];
  out: number | null;
  in: number | null;
}

export interface FitState {
  player: number | null;
  team: number | null;
}

export interface EraState {
  player: number | null;
  from: string | null;
  to: string | null;
}

export interface SideState {
  team: number | null;
  season: string | null;
  slots: Slot[];
}

export interface SimState {
  home: SideState;
  away: SideState;
  seed: number;
}

/** The season simulator: a team built from a season, and the team of that season it replaces. */
export interface SeasonState {
  team: number | null;
  /** The season the built team is from. */
  season: string | null;
  slots: Slot[];
  floor: number[];
  /** The season to play. */
  in: string | null;
  /** The team of that season the built team takes the place of. */
  replaces: number | null;
  seed: number;
}

export interface TradeState {
  a: number | null;
  b: number | null;
  aOut: number[];
  bOut: number[];
  /** `minutes` is a list of settings in the order they were made, not the final minutes; `minutesAfterTrade` turns them into minutes. Page and engine both use it. */
  minutes: Slot[];
}

// ---------------------------------------------------------------- encoding

/** Writes `key=value` for each non-empty value, in the order given. */
function query(pairs: readonly [string, string | null][]): string {
  return pairs
    .filter((pair): pair is [string, string] => pair[1] !== null && pair[1] !== "")
    .map(([key, value]) => `${key}=${value}`)
    .join("&");
}

function idText(id: number | null): string | null {
  return id === null ? null : String(id);
}

function slotText(slots: readonly Slot[]): string {
  const tenths = teamTenths(
    slots.map((s) => s.minutes),
    false,
  );
  return slots.map((s, i) => `${s.playerId}:${tenths[i] ?? 0}`).join(",");
}

function listText(ids: readonly number[]): string {
  return ids.join(",");
}

/** A year is written only with a team: without one it means nothing. */
function yearText(team: number | null, season: string | null): string | null {
  return team === null ? null : season;
}

export function encodeTeam(state: TeamState): string {
  return query([
    ["t", idText(state.team)],
    ["y", yearText(state.team, state.season)],
    ["s", slotText(state.slots)],
    ["f", listText(state.floor)],
  ]);
}

export function encodeSwap(state: SwapState): string {
  return query([
    ["t", idText(state.team)],
    ["s", slotText(state.slots)],
    ["o", idText(state.out)],
    ["i", idText(state.in)],
  ]);
}

export function encodeFit(state: FitState): string {
  return query([
    ["p", idText(state.player)],
    ["t", idText(state.team)],
  ]);
}

export function encodeEra(state: EraState): string {
  return query([
    ["p", idText(state.player)],
    ["from", state.from],
    ["to", state.to],
  ]);
}

export function encodeSim(state: SimState): string {
  return query([
    ["h", idText(state.home.team)],
    ["hy", yearText(state.home.team, state.home.season)],
    ["hs", slotText(state.home.slots)],
    ["a", idText(state.away.team)],
    ["ay", yearText(state.away.team, state.away.season)],
    ["as", slotText(state.away.slots)],
    ["seed", String(state.seed)],
  ]);
}

export function encodeSeason(state: SeasonState): string {
  return query([
    ["t", idText(state.team)],
    ["y", yearText(state.team, state.season)],
    ["s", slotText(state.slots)],
    ["f", listText(state.floor)],
    ["in", state.in],
    ["r", idText(state.replaces)],
    ["seed", String(state.seed)],
  ]);
}

export function encodeTrade(state: TradeState): string {
  return query([
    ["a", idText(state.a)],
    ["b", idText(state.b)],
    ["ao", listText(state.aOut)],
    ["bo", listText(state.bOut)],
    ["m", slotText(state.minutes)],
  ]);
}

// ---------------------------------------------------------------- decoding

/**
 * Merges equal sentences (a merged part names a player only if all of them named the same one)
 * and keeps at most MAX_DROPPED. When more remain, the last one says so, without a count: the
 * count would be of merged sentences, not of parts the link got wrong.
 */
export function summarise(parts: readonly Dropped[]): Dropped[] {
  const merged: Dropped[] = [];
  for (const part of parts) {
    const same = merged.find((m) => m.text === part.text);
    if (same === undefined) {
      merged.push({ ...part });
    } else if (same.playerId !== part.playerId) {
      same.playerId = null;
    }
  }
  if (merged.length <= MAX_DROPPED) return merged;
  const shown = merged.slice(0, MAX_DROPPED - 1);
  return [...shown, { text: OVERFLOW_TEXT, playerId: null }];
}

/** Collects the parts of one query and the sentences for the ones left out. */
class Parts {
  readonly params: URLSearchParams;
  private readonly dropped: Dropped[] = [];

  constructor(text: string) {
    // URLSearchParams never throws: a broken percent escape stays as typed and fails the check.
    this.params = new URLSearchParams(text);
  }

  get(key: string): string | null {
    return this.params.get(key);
  }

  drop(text: string, playerId: number | null = null): void {
    this.dropped.push({ text, playerId });
  }

  report(): Dropped[] {
    return summarise(this.dropped);
  }
}

/** Messages never echo what the link said, so odd text cannot reach the page. */
function readId(
  text: string | null,
  known: ReadonlySet<number>,
  label: string,
  parts: Parts,
): number | null {
  if (text === null || text === "") return null;
  if (!ID_TEXT.test(text)) {
    parts.drop(`The ${label} in the link is not a number, so it was left out.`);
    return null;
  }
  const id = Number(text);
  if (!known.has(id)) {
    parts.drop(`The ${label} is not in the data, so it was left out.`);
    return null;
  }
  return id;
}

function readSeason(
  text: string | null,
  known: ReadonlySet<string>,
  message: string,
  parts: Parts,
): string | null {
  if (text === null || text === "") return null;
  if (!known.has(text)) {
    parts.drop(message);
    return null;
  }
  return text;
}

function readSlot(
  item: string,
  known: ReadonlySet<number>,
  taken: Set<number>,
  parts: Parts,
): Slot | null {
  const bits = item.split(":");
  const [idPart, minutesPart] = bits;
  if (bits.length !== 2 || idPart === undefined || minutesPart === undefined) {
    parts.drop("A player in the link is cut short or malformed, so that place was left out.");
    return null;
  }
  if (!ID_TEXT.test(idPart) || !MINUTES_TEXT.test(minutesPart)) {
    parts.drop("A player in the link is malformed, so that place was left out.");
    return null;
  }
  const playerId = Number(idPart);
  if (!known.has(playerId)) {
    parts.drop("A player is not in the data, so that place was left out.");
    return null;
  }
  if (taken.has(playerId)) {
    parts.drop(ALREADY_PLACED_TEXT, playerId);
    return null;
  }
  const tenths = Number(minutesPart);
  const minutes = tenths / 10;
  if (tenths < 0 || minutes > MAX_MINUTES) {
    parts.drop(`A player has minutes outside 0 to ${MAX_MINUTES}, so it was left out.`, playerId);
    return null;
  }
  taken.add(playerId);
  return { playerId, minutes };
}

function readSlots(
  text: string | null,
  known: ReadonlySet<number>,
  taken: Set<number>,
  parts: Parts,
): Slot[] {
  if (text === null || text === "") return [];
  const slots: Slot[] = [];
  for (const item of text.split(",")) {
    const slot = readSlot(item, known, taken, parts);
    if (slot !== null) slots.push(slot);
  }
  return slots;
}

function readPlayerList(
  text: string | null,
  known: ReadonlySet<number>,
  taken: Set<number>,
  parts: Parts,
): number[] {
  if (text === null || text === "") return [];
  const ids: number[] = [];
  for (const item of text.split(",")) {
    const id = readId(item, known, "player", parts);
    if (id === null) continue;
    if (taken.has(id)) {
      parts.drop(ALREADY_PLACED_TEXT, id);
      continue;
    }
    taken.add(id);
    ids.push(id);
  }
  return ids;
}

function readFloor(text: string | null, known: ReadonlySet<number>, parts: Parts): number[] {
  const floor = readPlayerList(text, known, new Set(), parts);
  if (floor.length > MAX_FLOOR) {
    parts.drop(`Only ${MAX_FLOOR} players fit on the floor, so the rest were left out.`);
    return floor.slice(0, MAX_FLOOR);
  }
  return floor;
}

function readSeed(text: string | null, parts: Parts): number {
  if (text === null || text === "") return DEFAULT_SEED;
  if (!SEED_TEXT.test(text) || Number(text) > MAX_SEED) {
    parts.drop(`The seed must be a whole number up to ${MAX_SEED}, so the default was used.`);
    return DEFAULT_SEED;
  }
  return Number(text);
}

/** A team's year: 2025-26 when the link has none or its year is not in the data. */
function readYear(text: string | null, team: number | null, known: KnownIds, parts: Parts): string | null {
  if (team === null) return null;
  if (text === null || text === "") return LINK_SEASON;
  if (known.seasons.has(text)) return text;
  parts.drop(YEAR_TEXT);
  return LINK_SEASON;
}

/** The floor. With minutes given, the floor can only hold players who have minutes. */
function readTeamFloor(
  text: string | null,
  known: ReadonlySet<number>,
  slots: readonly Slot[],
  parts: Parts,
): number[] {
  const floor = readFloor(text, known, parts);
  if (slots.length === 0) return floor;
  const onTeam = new Set(slots.map((s) => s.playerId));
  return floor.filter((id) => {
    if (onTeam.has(id)) return true;
    parts.drop("A player on the floor is not in the team's minutes, so that player was left out.", id);
    return false;
  });
}

export function decodeTeam(text: string, known: KnownIds): Decoded<TeamState> {
  const parts = new Parts(text);
  const taken = new Set<number>();
  const team = readId(parts.get("t"), known.teams, "team", parts);
  const season = readYear(parts.get("y"), team, known, parts);
  const slots = readSlots(parts.get("s"), known.players, taken, parts);
  const floor = readTeamFloor(parts.get("f"), known.players, slots, parts);
  return { state: { team, season, slots, floor }, dropped: parts.report() };
}

export function decodeSwap(text: string, known: KnownIds): Decoded<SwapState> {
  const parts = new Parts(text);
  const team = readId(parts.get("t"), known.teams, "team", parts);
  const slots = readSlots(parts.get("s"), known.players, new Set(), parts);
  const out = readId(parts.get("o"), known.players, "player", parts);
  let incoming = readId(parts.get("i"), known.players, "player", parts);
  if (incoming !== null && incoming === out) {
    parts.drop(
      "The player going out cannot also come in, so the incoming player was left out.",
      incoming,
    );
    incoming = null;
  } else if (incoming !== null && slots.some((s) => s.playerId === incoming)) {
    parts.drop("The incoming player is already on the team, so that player was left out.", incoming);
    incoming = null;
  }
  return { state: { team, slots, out, in: incoming }, dropped: parts.report() };
}

export function decodeFit(text: string, known: KnownIds): Decoded<FitState> {
  const parts = new Parts(text);
  const player = readId(parts.get("p"), known.players, "player", parts);
  const team = readId(parts.get("t"), known.teams, "team", parts);
  return { state: { player, team }, dropped: parts.report() };
}

export function decodeEra(text: string, known: KnownIds): Decoded<EraState> {
  const parts = new Parts(text);
  const player = readId(parts.get("p"), known.eraPlayers, "player", parts);
  const from = readSeason(
    parts.get("from"),
    known.seasons,
    "The season played is not in the data, so it was left out.",
    parts,
  );
  const to = readSeason(
    parts.get("to"),
    known.seasons,
    "The season to move to is not in the data, so it was left out.",
    parts,
  );
  return { state: { player, from, to }, dropped: parts.report() };
}

/**
 * A player listed twice on one side is dropped here. A player on both sides is kept on both: which
 * side that player leaves depends on the rosters, so the page settles it (`startSim`).
 */
export function decodeSim(text: string, known: KnownIds): Decoded<SimState> {
  const parts = new Parts(text);
  const homeTeam = readId(parts.get("h"), known.teams, "home team", parts);
  const homeSeason = readYear(parts.get("hy"), homeTeam, known, parts);
  const homeSlots = readSlots(parts.get("hs"), known.players, new Set(), parts);
  const awayTeam = readId(parts.get("a"), known.teams, "away team", parts);
  const awaySeason = readYear(parts.get("ay"), awayTeam, known, parts);
  const awaySlots = readSlots(parts.get("as"), known.players, new Set(), parts);
  const seed = readSeed(parts.get("seed"), parts);
  return {
    state: {
      home: { team: homeTeam, season: homeSeason, slots: homeSlots },
      away: { team: awayTeam, season: awaySeason, slots: awaySlots },
      seed,
    },
    dropped: parts.report(),
  };
}

/** The season simulator: the built team as the team page reads it, the season to play and the team it replaces. */
export function decodeSeason(text: string, known: KnownIds): Decoded<SeasonState> {
  const parts = new Parts(text);
  const taken = new Set<number>();
  const team = readId(parts.get("t"), known.teams, "team", parts);
  const season = readYear(parts.get("y"), team, known, parts);
  const slots = readSlots(parts.get("s"), known.players, taken, parts);
  const floor = readTeamFloor(parts.get("f"), known.players, slots, parts);
  const playing = readSeason(
    parts.get("in"),
    known.seasons,
    "The season to play is not in the data, so it was left out.",
    parts,
  );
  const replaces = readId(parts.get("r"), known.teams, "team to replace", parts);
  const seed = readSeed(parts.get("seed"), parts);
  return {
    state: { team, season, slots, floor, in: playing, replaces, seed },
    dropped: parts.report(),
  };
}

export function decodeTrade(text: string, known: KnownIds): Decoded<TradeState> {
  const parts = new Parts(text);
  const a = readId(parts.get("a"), known.teams, "team", parts);
  let b = readId(parts.get("b"), known.teams, "team", parts);
  if (b !== null && b === a) {
    parts.drop("Both sides of the trade cannot be the same team, so the second side was left out.");
    b = null;
  }
  const traded = new Set<number>();
  const aOut = readPlayerList(parts.get("ao"), known.players, traded, parts);
  const bOut = readPlayerList(parts.get("bo"), known.players, traded, parts);
  const minutes = readSlots(parts.get("m"), known.players, new Set(), parts);
  return { state: { a, b, aOut, bOut, minutes }, dropped: parts.report() };
}
