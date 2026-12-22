/**
 * The state of each tool, written into the query string so a result can be shared.
 *
 * Encoding is plain text: `key=value` pairs joined by `&`, ids as numbers, minutes with one
 * decimal, slots as `id:minutes` joined by `,`. Decoding never throws. Anything unknown,
 * malformed, duplicated or out of range is left out, and each left-out part adds one plain
 * sentence to `dropped`, so the page can say what it did not use.
 */
import { MAX_MINUTES } from "@/lib/data/load";
import type { Slot } from "@/lib/data/types";

export const DEFAULT_SEED = 42;
const MAX_FLOOR = 5;
const MAX_SEED = 2 ** 31 - 1;
const ID_TEXT = /^\d{1,9}$/;
const SEED_TEXT = /^\d{1,10}$/;
const MINUTES_TEXT = /^-?\d{1,3}(\.\d+)?$/;

/** The ids and seasons the data actually has. Anything else in a link is dropped. */
export interface KnownIds {
  readonly players: ReadonlySet<number>;
  readonly teams: ReadonlySet<number>;
  readonly seasons: ReadonlySet<string>;
}

export interface Decoded<S> {
  state: S;
  dropped: string[];
}

export interface TeamState {
  team: number | null;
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
  slots: Slot[];
}

export interface SimState {
  home: SideState;
  away: SideState;
  seed: number;
}

export interface TradeState {
  a: number | null;
  b: number | null;
  aOut: number[];
  bOut: number[];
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
  return slots.map((s) => `${s.playerId}:${s.minutes.toFixed(1)}`).join(",");
}

function listText(ids: readonly number[]): string {
  return ids.join(",");
}

export function encodeTeam(state: TeamState): string {
  return query([
    ["t", idText(state.team)],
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
    ["hs", slotText(state.home.slots)],
    ["a", idText(state.away.team)],
    ["as", slotText(state.away.slots)],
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

/** Collects the parts of one query and the sentences for the ones left out. */
class Parts {
  readonly params: URLSearchParams;
  readonly dropped: string[] = [];

  constructor(text: string) {
    // URLSearchParams never throws: a broken percent escape stays as typed and fails the check.
    this.params = new URLSearchParams(text);
  }

  get(key: string): string | null {
    return this.params.get(key);
  }

  drop(message: string): void {
    this.dropped.push(message);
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
    parts.drop(`The ${label} ${id} is not in the data, so it was left out.`);
    return null;
  }
  return id;
}

function readSeason(
  text: string | null,
  known: ReadonlySet<string>,
  label: string,
  parts: Parts,
): string | null {
  if (text === null || text === "") return null;
  if (!known.has(text)) {
    parts.drop(`The ${label} season is not in the data, so it was left out.`);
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
    parts.drop(`Player ${playerId} is not in the data, so that place was left out.`);
    return null;
  }
  if (taken.has(playerId)) {
    parts.drop(`Player ${playerId} is already placed, so this place was left out.`);
    return null;
  }
  const minutes = Math.round(Number(minutesPart) * 10) / 10;
  if (minutes < 0 || minutes > MAX_MINUTES) {
    parts.drop(`Player ${playerId} has minutes outside 0 to ${MAX_MINUTES}, so it was left out.`);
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
      parts.drop(`Player ${id} is already placed, so this place was left out.`);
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

export function decodeTeam(text: string, known: KnownIds): Decoded<TeamState> {
  const parts = new Parts(text);
  const taken = new Set<number>();
  const team = readId(parts.get("t"), known.teams, "team", parts);
  const slots = readSlots(parts.get("s"), known.players, taken, parts);
  const floor = readFloor(parts.get("f"), known.players, parts);
  return { state: { team, slots, floor }, dropped: parts.dropped };
}

export function decodeSwap(text: string, known: KnownIds): Decoded<SwapState> {
  const parts = new Parts(text);
  const team = readId(parts.get("t"), known.teams, "team", parts);
  const slots = readSlots(parts.get("s"), known.players, new Set(), parts);
  const out = readId(parts.get("o"), known.players, "player", parts);
  const incoming = readId(parts.get("i"), known.players, "player", parts);
  return { state: { team, slots, out, in: incoming }, dropped: parts.dropped };
}

export function decodeFit(text: string, known: KnownIds): Decoded<FitState> {
  const parts = new Parts(text);
  const player = readId(parts.get("p"), known.players, "player", parts);
  const team = readId(parts.get("t"), known.teams, "team", parts);
  return { state: { player, team }, dropped: parts.dropped };
}

export function decodeEra(text: string, known: KnownIds): Decoded<EraState> {
  const parts = new Parts(text);
  const player = readId(parts.get("p"), known.players, "player", parts);
  const from = readSeason(parts.get("from"), known.seasons, "first", parts);
  const to = readSeason(parts.get("to"), known.seasons, "last", parts);
  return { state: { player, from, to }, dropped: parts.dropped };
}

export function decodeSim(text: string, known: KnownIds): Decoded<SimState> {
  const parts = new Parts(text);
  const taken = new Set<number>();
  const homeTeam = readId(parts.get("h"), known.teams, "home team", parts);
  const homeSlots = readSlots(parts.get("hs"), known.players, taken, parts);
  const awayTeam = readId(parts.get("a"), known.teams, "away team", parts);
  const awaySlots = readSlots(parts.get("as"), known.players, taken, parts);
  const seed = readSeed(parts.get("seed"), parts);
  return {
    state: {
      home: { team: homeTeam, slots: homeSlots },
      away: { team: awayTeam, slots: awaySlots },
      seed,
    },
    dropped: parts.dropped,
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
  return { state: { a, b, aOut, bOut, minutes }, dropped: parts.dropped };
}
