import type { Zone } from "./types";

/**
 * The five places on a half court, in the order the mockup draws them. Coordinates are in the
 * court's own 500 by 380 drawing (baseline at the top), so they scale with the court.
 */
export const FIVE_SPOTS: readonly { name: string; x: number; y: number }[] = [
  { name: "Top", x: 250, y: 318 },
  { name: "Right wing", x: 392, y: 262 },
  { name: "Right block", x: 292, y: 108 },
  { name: "Left wing", x: 88, y: 176 },
  { name: "Right corner", x: 438, y: 92 },
];

export const COURT_WIDTH = 500;
export const COURT_HEIGHT = 380;

/** A table with more than one court names the court in every place, so "Right corner" is never alone. */
export function isMultiCourt(zones: readonly Zone[]): boolean {
  return zones.filter((zone) => zone.kind === "spots").length > 1;
}

function spotName(index: number): string {
  return FIVE_SPOTS[index]?.name ?? `Place ${index + 1}`;
}

/** The name of a place as a player would say it: "Left wing", "Home, right corner", or the tray's label. */
export function placeName(zone: Zone, index: number, multi: boolean): string {
  if (zone.kind === "tray") return zone.label;
  return multi ? `${zone.label}, ${spotName(index).toLowerCase()}` : spotName(index);
}

/**
 * The same place inside a sentence: "the left wing", "the right corner of Home", "the bench".
 * A court's own label is used as it is written, never lowercased: it may be a name.
 */
export function placePhrase(zone: Zone, index: number, multi: boolean): string {
  if (zone.kind === "tray") return zone.phrase;
  const spot = spotName(index).toLowerCase();
  return multi ? `the ${spot} of ${zone.phrase}` : `the ${spot}`;
}

/** Where a name hangs: centred under its disc, or from the court's right edge when it is too wide for that. */
export type TagSide = "centre" | "end";

/** A place this close to the right side of the court hangs a wide name from that side. */
const EDGE_SHARE = 0.3;

/**
 * Where a place's name hangs, so that it stays inside the court. Set by the place's x in the drawing.
 * A name on the left needs no side of its own: a centred name that is too wide starts at the left edge.
 */
export function tagSide(index: number): TagSide {
  const x = (FIVE_SPOTS[index]?.x ?? COURT_WIDTH / 2) / COURT_WIDTH;
  return x > 1 - EDGE_SHARE ? "end" : "centre";
}
