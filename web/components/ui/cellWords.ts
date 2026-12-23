import type { ReactNode } from "react";

/**
 * How the text of a table cell may wrap. A browser breaks a line at a hyphen as well as at a space,
 * and only the text itself says whether that is wanted, so the table asks these rules.
 */

/** The longest part of a name, in letters, that always stays whole. It fits a 320px screen. */
const LONGEST_WHOLE_PART = 12;

/**
 * True when a cell stays on one line: a figure ("24.0", "12 of 48") or one word ("C-F"). Several
 * words without a figure, such as "not recorded", may wrap between them.
 */
export function staysWhole(cell: ReactNode, numeric: boolean): boolean {
  if (typeof cell !== "string") return numeric;
  return !/\s/.test(cell) || (numeric && /\d/.test(cell));
}

/**
 * True when a name has a part too long for a phone's column, which may then break inside. The parts
 * of a name end at spaces and hyphens. Anything but plain text may break, as its length is unknown.
 * A player's name belongs in the row header (a `rowHeader` column), the only cell this applies to.
 * A name in a plain cell gets no such rule, so it breaks only where the browser allows.
 */
export function mayBreakInside(name: ReactNode): boolean {
  if (typeof name !== "string") return true;
  return name.split(/[\s-]+/).some((part) => part.length > LONGEST_WHOLE_PART);
}
