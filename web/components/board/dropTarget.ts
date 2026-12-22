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

/** One tray on this table: its box, and the discs in it in order. The end slot is not a disc. */
export interface TrayArea {
  zone: string;
  rect: Box;
  discs: readonly Slot[];
}

/**
 * The place a dragged disc lands on, judged by the disc's centre. A spot takes the nearest
 * spot within one disc diameter. A tray disc takes the place before that player. Anywhere else
 * in a tray is the end of that tray. Nothing else is a place, so a drop elsewhere returns null.
 */
export function dropPlace(
  centre: Point,
  diameter: number,
  spots: readonly Slot[],
  trays: readonly TrayArea[],
): Place | null {
  const spot = nearest(centre, spots, diameter);
  if (spot !== null) return spot.place;
  for (const tray of trays) {
    const disc = nearest(centre, tray.discs, diameter);
    if (disc !== null) return disc.place;
    if (inside(centre, tray.rect)) return { zone: tray.zone, index: tray.discs.length };
  }
  return null;
}

function nearest(centre: Point, slots: readonly Slot[], reach: number): Slot | null {
  let best: Slot | null = null;
  let bestDistance = reach;
  for (const slot of slots) {
    const distance = Math.hypot(slot.centre.x - centre.x, slot.centre.y - centre.y);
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
  for (const el of root.querySelectorAll<HTMLElement>("[data-zone][data-index]")) {
    const disc = el.querySelector<HTMLElement>("[data-disc]");
    if (disc === null || el.dataset.zone === undefined) continue;
    const slot: Slot = {
      place: { zone: el.dataset.zone, index: Number(el.dataset.index) },
      centre: centreOf(disc.getBoundingClientRect()),
    };
    if (el.dataset.kind === "spot") spots.push(slot);
    else if (el.dataset.end === undefined) discs.set(slot.place.zone, [...(discs.get(slot.place.zone) ?? []), slot]);
  }
  const trays: TrayArea[] = [];
  for (const el of root.querySelectorAll<HTMLElement>("[data-tray]")) {
    const zone = el.dataset.tray ?? "";
    trays.push({ zone, rect: el.getBoundingClientRect(), discs: discs.get(zone) ?? [] });
  }
  return { spots, trays };
}
