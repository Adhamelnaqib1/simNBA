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

/** The name of a place as a player would say it: "Left wing", or the tray's label. */
export function placeName(zoneKind: "spots" | "tray", zoneLabel: string, index: number): string {
  if (zoneKind === "tray") return zoneLabel;
  return FIVE_SPOTS[index]?.name ?? `Place ${index + 1}`;
}

/** The same place inside a sentence: "the left wing", "the bench". */
export function placePhrase(zoneKind: "spots" | "tray", zoneLabel: string, index: number): string {
  return `the ${placeName(zoneKind, zoneLabel, index).toLowerCase()}`;
}
