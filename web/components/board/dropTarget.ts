import type { Place } from "./types";
import type { Point } from "./dragState";

/** A place or a disc in a tray, with the centre of its disc. */
export interface Slot {
  place: Place;
  centre: Point;
}

export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/** One tray on this table: its box, its players' discs in order, and its end slot if it is shown. */
export interface TrayArea {
  zone: string;
  rect: Box;
  discs: readonly Slot[];
  end: Slot | null;
}

/**
 * The place a dragged disc lands on, judged by the disc's centre. A spot takes the nearest spot
 * within one disc diameter. Otherwise the tray that holds the centre decides, and only its own
 * discs and end slot count: a disc of another tray, even one scrolled out of sight nearby, is no
 * target. In that tray, which is one row, the disc or end slot nearest sideways wins, however far it
 * is; a disc means the place before it. Nothing else is a place, so a drop elsewhere returns null.
 */
export function dropPlace(
  centre: Point,
  diameter: number,
  spots: readonly Slot[],
  trays: readonly TrayArea[],
): Place | null {
  const spot = nearest(spots, (slot) => Math.hypot(slot.centre.x - centre.x, slot.centre.y - centre.y), diameter);
  if (spot !== null) return spot.place;
  const tray = trays.find((area) => inside(centre, area.rect));
  if (tray === undefined) return null;
  return trayPlace(centre, tray);
}

function trayPlace(centre: Point, tray: TrayArea): Place {
  const end: Place = { zone: tray.zone, index: tray.discs.length };
  const last = tray.discs.at(-1);
  if (tray.end === null && (last === undefined || centre.x > last.centre.x)) return end;
  // The end slot is a candidate like any disc: left out, the last player would take drops meant for it.
  const candidates = tray.end === null ? tray.discs : [...tray.discs, tray.end];
  const sideways = (slot: Slot): number => Math.abs(slot.centre.x - centre.x);
  return nearest(candidates, sideways, Infinity)?.place ?? end;
}

function nearest(slots: readonly Slot[], distanceTo: (slot: Slot) => number, reach: number): Slot | null {
  let best: Slot | null = null;
  let bestDistance = reach;
  for (const slot of slots) {
    const distance = distanceTo(slot);
    if (distance <= bestDistance) {
      best = slot;
      bestDistance = distance;
    }
  }
  return best;
}

function inside(point: Point, box: Box): boolean {
  return point.x >= box.left && point.x <= box.right && point.y >= box.top && point.y <= box.bottom;
}

function centreOf(rect: DOMRect): Point {
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

/**
 * The places of one table, read from its DOM. Only elements inside `root` count, so a place on
 * another board is never a target. A place's disc is the element marked data-disc.
 */
export function readTargets(root: HTMLElement): { spots: Slot[]; trays: TrayArea[] } {
  const spots: Slot[] = [];
  const discs = new Map<string, Slot[]>();
  const ends = new Map<string, Slot>();
  for (const el of root.querySelectorAll<HTMLElement>("[data-zone][data-index]")) {
    const disc = el.querySelector<HTMLElement>("[data-disc]");
    if (disc === null || el.dataset.zone === undefined) continue;
    const slot: Slot = {
      place: { zone: el.dataset.zone, index: Number(el.dataset.index) },
      centre: centreOf(disc.getBoundingClientRect()),
    };
    if (el.dataset.kind === "spot") spots.push(slot);
    else if (el.dataset.end !== undefined) ends.set(slot.place.zone, slot);
    else discs.set(slot.place.zone, [...(discs.get(slot.place.zone) ?? []), slot]);
  }
  const trays: TrayArea[] = [];
  for (const el of root.querySelectorAll<HTMLElement>("[data-tray]")) {
    const zone = el.dataset.tray ?? "";
    // The well, not the list: a magnet let go over the gutter beside a scrolling list still lands on the tray.
    const well = el.parentElement ?? el;
    trays.push({ zone, rect: well.getBoundingClientRect(), discs: discs.get(zone) ?? [], end: ends.get(zone) ?? null });
  }
  return { spots, trays };
}
