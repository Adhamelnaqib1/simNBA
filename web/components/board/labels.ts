import type { Position } from "@/lib/data/types";

import { placeName, placePhrase } from "./spots";
import type { BoardPlayer, Zone } from "./types";

export interface NameParts {
  first: string;
  /** The last name with any suffix (Jr., II, III) kept on it. */
  last: string;
}

/**
 * Splits a name at its first space. Everything after it is the last name, so "Van Dijk",
 * "Montgomery-Okonkwo-Lindqvist III" and any suffix (Jr., II, III) stay together.
 */
export function splitName(name: string): NameParts {
  const tokens = name.trim().split(/\s+/);
  const [first = "", ...rest] = tokens;
  if (rest.length === 0) return { first: "", last: first };
  return { first, last: rest.join(" ") };
}

/** "Ja. Williams" style: the first letters of the first name, then the last name. */
function initialTag(parts: NameParts & { id: number }, letters: number): string {
  const first = parts.first.replace(/\.$/, "");
  return first === "" ? parts.last : `${first.slice(0, letters)}. ${parts.last}`;
}

/**
 * Tag text for each player on one table. The last name is used unless another player on the
 * table has the same one; then the first initial is added, and more letters until the tags differ.
 */
export function tagLabels(players: readonly { id: number; name: string }[]): Map<number, string> {
  const byLast = new Map<string, (NameParts & { id: number })[]>();
  for (const player of players) {
    const parts = { id: player.id, ...splitName(player.name) };
    byLast.set(parts.last, [...(byLast.get(parts.last) ?? []), parts]);
  }
  const labels = new Map<number, string>();
  for (const group of byLast.values()) {
    for (const [id, label] of groupLabels(group)) labels.set(id, label);
  }
  return labels;
}

function groupLabels(group: (NameParts & { id: number })[]): [number, string][] {
  if (group.length === 1) {
    const [only] = group;
    return only ? [[only.id, only.last]] : [];
  }
  const longest = Math.max(...group.map((p) => p.first.replace(/\.$/, "").length));
  for (let letters = 1; letters <= longest; letters += 1) {
    const tags = group.map((p): [number, string] => [p.id, initialTag(p, letters)]);
    if (new Set(tags.map(([, tag]) => tag)).size === group.length) return tags;
  }
  return group.map((p): [number, string] => [p.id, p.first ? `${p.first} ${p.last}` : p.last]);
}

/** Cuts text to `limit` characters, the last one an ellipsis. Counts characters, not UTF-16 units. */
export function cutText(text: string, limit: number): string {
  const chars = Array.from(text);
  if (chars.length <= limit) return text;
  return `${chars.slice(0, limit - 1).join("")}…`;
}

export interface PositionText {
  /** The letters on the disc: "G", "G-F", or "?". */
  text: string;
  /** Two letters get a smaller disc type. */
  two: boolean;
  /** How the position is said in a name. */
  phrase: string;
}

export function positionText(pos: Position | null): PositionText {
  if (pos === null) return { text: "?", two: false, phrase: "position unknown" };
  return { text: pos, two: pos.includes("-"), phrase: `position ${pos}` };
}

/** What a press on a magnet does on a table you can move magnets on. */
export const TAP_HINT = "Tap to pick up.";

/**
 * The accessible name of a magnet: full name, position, where the player is, no rating when that is so,
 * then what a press does.
 */
export function magnetLabel(
  player: Pick<BoardPlayer, "name" | "pos" | "rated">,
  where: string,
  hint: string,
): string {
  const parts = [
    player.name,
    positionText(player.pos).phrase,
    player.rated ? null : "no rating",
    where,
  ].filter((part): part is string => part !== null);
  return `${parts.join(", ")}. ${hint}`;
}

/** What an empty place or the end of a tray says: "Left wing, empty", or what a press would do. */
export function emptyPlaceLabel(zone: Zone, index: number, multi: boolean, mover: string | null): string {
  if (mover === null) {
    return zone.kind === "tray" ? `${zone.label}, end` : `${placeName(zone, index, multi)}, empty`;
  }
  if (zone.kind === "tray") return `Put ${mover} at the end of ${placePhrase(zone, index, multi)}`;
  return `Put ${mover} on ${placePhrase(zone, index, multi)}`;
}

/** What a press on a magnet would do while another player is picked up. */
export function dropLabel(zone: Zone, index: number, multi: boolean, mover: string, occupant: string): string {
  if (zone.kind === "spots") {
    return `Put ${mover} on ${placePhrase(zone, index, multi)}, in place of ${occupant}`;
  }
  return `Put ${mover} on ${placePhrase(zone, index, multi)}, before ${occupant}`;
}
