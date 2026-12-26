/**
 * Minutes for one team: each player's minutes, with the team at 240.0 and nobody above 48.0.
 *
 * Every sum is done in whole tenths of a minute (2400 is 240.0), so nothing drifts. The rules:
 * a share that would pass a player's 48.0 goes on to the others in proportion until it is placed;
 * a player at 0.0 takes nothing while others can take minutes; rounding goes to the largest
 * remainder, earlier slot first on a tie. When the players who were already there are all at 48,
 * the players the call brings in rise, evenly, to 48. Input is never mutated.
 */
import type { Slot } from "@/lib/data/types";

/** Tenths of a minute: 2400 is the team's 240.0. */
const TEAM = 2400;
/** Tenths of a minute: 480 is a player's 48.0. */
const CAP = 480;

export interface MinutesChange {
  readonly slots: Slot[];
  /** Ids whose minutes changed because of the call, without the player asked about. */
  readonly moved: readonly number[];
}

/** One slot while a call is worked out. `before` is null for a player the call adds. */
interface Entry {
  readonly playerId: number;
  tenths: number;
  /** A pinned entry keeps the minutes the call gave it; the others share what is left. */
  pinned: boolean;
  /** A raisable entry is one the call brings in: it rises to 48 when the others cannot fill the team. */
  raisable: boolean;
  readonly before: number | null;
}

function sum(values: readonly number[]): number {
  return values.reduce((acc, v) => acc + v, 0);
}

function assertFinite(minutes: number): void {
  if (!Number.isFinite(minutes)) {
    throw new RangeError(`Minutes must be a finite number, got ${minutes}.`);
  }
}

/** One player's minutes as whole tenths, held to 0 to 48.0. Used for a value the user sets. */
function toTenths(minutes: number): number {
  assertFinite(minutes);
  return Math.min(CAP, Math.max(0, Math.round(minutes * 10)));
}

/**
 * A whole team's minutes as whole tenths. Each figure is floored; the tenths still missing go to
 * the largest remainders (earlier slot first on a tie), so a team that adds to 240 comes to exactly
 * 2400. Rounding each figure alone would move the others, so the team is rounded as one.
 * The URL writes minutes with this same rule (`limit` false), so a shared link keeps the team's
 * figures exactly as the page shows them.
 */
export function teamTenths(minutes: readonly number[], limit: boolean): number[] {
  const exact = minutes.map((m) => {
    assertFinite(m);
    const clamped = limit ? Math.min(48, Math.max(0, m)) : m;
    // Six decimals first, so 4.3 - 1.6 (26.999999999999996 times ten) reads as 27 and not 26.
    return Number((clamped * 10).toFixed(6));
  });
  const target = Math.round(sum(exact));
  const whole = exact.map((x) => Math.floor(x));
  let missing = target - sum(whole);
  const byRemainder = exact
    .map((x, i) => ({ i, rest: x - Math.floor(x) }))
    .sort((a, b) => b.rest - a.rest || a.i - b.i);
  for (const { i } of byRemainder) {
    if (missing <= 0) break;
    whole[i] = (whole[i] ?? 0) + 1;
    missing -= 1;
  }
  return whole;
}

function assertUnique(ids: readonly number[], what: string): void {
  const seen = new Set<number>();
  for (const id of ids) {
    if (seen.has(id)) throw new RangeError(`Player ${id} is ${what}.`);
    seen.add(id);
  }
}

function toEntries(slots: readonly Slot[]): Entry[] {
  assertUnique(
    slots.map((s) => s.playerId),
    "listed twice on the team",
  );
  const tenths = teamTenths(
    slots.map((s) => s.minutes),
    true,
  );
  return slots.map((s, i) => {
    const value = tenths[i] ?? 0;
    return { playerId: s.playerId, tenths: value, pinned: false, raisable: false, before: value };
  });
}

function findEntry(entries: readonly Entry[], playerId: number): Entry {
  const found = entries.find((e) => e.playerId === playerId);
  if (found === undefined) throw new RangeError(`Player ${playerId} is not on the team.`);
  return found;
}

/** Splits `amount` into whole tenths in proportion to `weights`. Largest remainder, earlier index first. */
function proportional(weights: readonly number[], amount: number): number[] {
  const total = sum(weights);
  if (amount === 0 || total === 0) return weights.map(() => 0);
  const parts = weights.map((w) => Math.floor((amount * w) / total));
  let missing = amount - sum(parts);
  const order = weights
    .map((w, i) => ({ i, rest: (amount * w) % total }))
    .sort((a, b) => b.rest - a.rest || a.i - b.i);
  for (const { i } of order) {
    if (missing <= 0) break;
    parts[i] = (parts[i] ?? 0) + 1;
    missing -= 1;
  }
  return parts;
}

/** Takes `amount` tenths off `values` in proportion to what each has. */
function lowerBy(values: number[], amount: number): void {
  const cut = proportional(values, amount);
  values.forEach((v, i) => {
    values[i] = v - (cut[i] ?? 0);
  });
}

/**
 * Adds `amount` tenths to the players at `pool`, in proportion to `weights`, never past the cap.
 * What is over a cap goes on to the rest in the next round. Returns what could not be placed.
 */
function raise(
  values: number[],
  pool: readonly number[],
  weights: readonly number[],
  amount: number,
): number {
  let open = pool.filter((i) => (values[i] ?? 0) < CAP);
  let left = amount;
  while (left > 0 && open.length > 0) {
    const shares = proportional(
      open.map((i) => weights[i] ?? 0),
      left,
    );
    const over = open.flatMap((i, k) => ((values[i] ?? 0) + (shares[k] ?? 0) > CAP ? [k] : []));
    if (over.length === 0) {
      open.forEach((i, k) => {
        values[i] = (values[i] ?? 0) + (shares[k] ?? 0);
      });
      return 0;
    }
    for (const k of over) {
      const i = open[k] ?? 0;
      left -= CAP - (values[i] ?? 0);
      values[i] = CAP;
    }
    open = open.filter((i) => (values[i] ?? 0) < CAP);
  }
  return left;
}

/**
 * Adds `amount` tenths across `pool`: to the players with minutes first, in proportion, and to the
 * players at 0.0 only when nobody with minutes can take more, equally. Whatever no one can take is
 * left unplaced, so the players stay at the cap.
 */
function growWithin(values: number[], pool: readonly number[], amount: number): void {
  const weights = [...values];
  const withMinutes = pool.filter((i) => (values[i] ?? 0) > 0);
  const left = raise(values, withMinutes, weights, amount);
  if (left > 0) raise(values, pool, values.map(() => 1), left);
}

/** Brings the free players to `target` tenths. Taking away is in proportion; adding is `growWithin`. */
function fitTo(values: number[], target: number): void {
  const now = sum(values);
  if (target <= now) {
    lowerBy(values, now - target);
    return;
  }
  growWithin(
    values,
    values.map((_, i) => i),
    target - now,
  );
}

/**
 * Gives every entry its tenths. Pinned ones keep the minutes the call gave them; the free ones share
 * what is left of TEAM. If the team is still short (the free players are all at 48), the raisable
 * ones, the players the call brings in, rise evenly to 48 to make it up. Whatever still cannot be
 * placed stays short: the value a user set is never moved for it.
 */
function settle(entries: Entry[]): void {
  const pinned = entries.filter((e) => e.pinned);
  const free = entries.filter((e) => !e.pinned);
  const pinnedValues = pinned.map((e) => e.tenths);
  const pinnedSum = sum(pinnedValues);
  if (pinnedSum > TEAM) {
    // Only with a team already far over 240: the pinned players give up the excess.
    lowerBy(pinnedValues, pinnedSum - TEAM);
    pinned.forEach((e, i) => {
      e.tenths = pinnedValues[i] ?? 0;
    });
    free.forEach((e) => {
      e.tenths = 0;
    });
    return;
  }
  const freeValues = free.map((e) => e.tenths);
  fitTo(freeValues, TEAM - pinnedSum);
  free.forEach((e, i) => {
    e.tenths = freeValues[i] ?? 0;
  });

  const short = TEAM - sum(entries.map((e) => e.tenths));
  if (short > 0) {
    const values = entries.map((e) => e.tenths);
    const pool = entries.flatMap((e, i) => (e.raisable ? [i] : []));
    growWithin(values, pool, short);
    entries.forEach((e, i) => {
      e.tenths = values[i] ?? 0;
    });
  }
}

/** The result: slots in order, and the players whose minutes moved without being asked about. */
function finish(entries: readonly Entry[], asked: readonly number[]): MinutesChange {
  const moved = entries
    .filter((e) => e.before !== null && e.tenths !== e.before && !asked.includes(e.playerId))
    .map((e) => e.playerId);
  return {
    slots: entries.map((e) => ({ playerId: e.playerId, minutes: e.tenths / 10 })),
    moved,
  };
}

/** Sets one player's minutes; the others share the difference in proportion, so the team stays at 240. */
export function setMinutes(slots: readonly Slot[], playerId: number, minutes: number): MinutesChange {
  const entries = toEntries(slots);
  const target = findEntry(entries, playerId);
  target.tenths = toTenths(minutes);
  target.pinned = true;
  settle(entries);
  return finish(entries, [playerId]);
}

/** Adds a player with these minutes; the others make room in proportion, or the new player rises to fill it. */
export function addSlot(slots: readonly Slot[], playerId: number, minutes: number): MinutesChange {
  const entries = toEntries(slots);
  if (entries.some((e) => e.playerId === playerId)) {
    throw new RangeError(`Player ${playerId} is already on the team.`);
  }
  entries.push({
    playerId,
    tenths: toTenths(minutes),
    pinned: true,
    raisable: true,
    before: null,
  });
  settle(entries);
  return finish(entries, [playerId]);
}

/** Removes a player; the others take that player's minutes in proportion. */
export function removeSlot(slots: readonly Slot[], playerId: number): MinutesChange {
  const entries = toEntries(slots);
  findEntry(entries, playerId);
  const kept = entries.filter((e) => e.playerId !== playerId);
  settle(kept);
  return finish(kept, []);
}

/**
 * Puts `incoming` in place of `outgoing`. The outgoing players are ranked by minutes (earlier slot
 * first on a tie); the first new player takes the minutes and the place of the top one, and so on.
 * Extra outgoing players leave, and their minutes are shared by the others. Extra incoming players
 * are added at the end with 0.0.
 */
export function replaceSlots(
  slots: readonly Slot[],
  outgoing: readonly number[],
  incoming: readonly number[],
): MinutesChange {
  const entries = toEntries(slots);
  assertUnique(outgoing, "listed twice to leave");
  assertUnique(incoming, "listed twice to join");
  for (const id of outgoing) findEntry(entries, id);
  for (const id of incoming) {
    if (entries.some((e) => e.playerId === id)) {
      throw new RangeError(`Player ${id} is already on the team.`);
    }
  }

  const leaving = entries.filter((e) => outgoing.includes(e.playerId));
  const ranked = [...leaving].sort(
    (a, b) => b.tenths - a.tenths || entries.indexOf(a) - entries.indexOf(b),
  );
  const replacing = new Map<Entry, number>();
  ranked.forEach((e, rank) => {
    const newId = incoming[rank];
    if (newId !== undefined) replacing.set(e, newId);
  });

  const next: Entry[] = [];
  for (const e of entries) {
    if (!outgoing.includes(e.playerId)) {
      next.push(e);
      continue;
    }
    const newId = replacing.get(e);
    if (newId !== undefined) {
      next.push({
        playerId: newId,
        tenths: e.tenths,
        pinned: true,
        raisable: true,
        before: null,
      });
    }
  }
  incoming.slice(ranked.length).forEach((playerId) => {
    next.push({ playerId, tenths: 0, pinned: true, raisable: true, before: null });
  });

  settle(next);
  return finish(next, incoming);
}

/** The team's minutes as a number of minutes, one decimal. */
export function totalMinutes(slots: readonly Slot[]): number {
  return sum(
    teamTenths(
      slots.map((s) => s.minutes),
      false,
    ),
  ) / 10;
}
