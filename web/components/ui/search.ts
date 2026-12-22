/**
 * Player search. A name matches when every word typed starts some word in it, in any order, or
 * when the typed letters (spaces left out) start the whole name, so "karlanthony" finds
 * "Karl-Anthony". Case, accents, full stops, apostrophes and hyphens do not count: a hyphen is a
 * space, and đ, ø and ł fold to d, o and l. "pj washington" finds "P.J. Washington".
 */

interface NameKey {
  /** Words separated by single spaces. */
  readonly words: string;
  /** The same letters with every space left out. */
  readonly squashed: string;
}

const keys = new WeakMap<object, NameKey>();

/** Lower case, accents removed, folded letters, hyphens as spaces, dots and apostrophes dropped. */
export function normalizeForSearch(text: string): string {
  return text
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/đ/g, "d")
    .replace(/ø/g, "o")
    .replace(/ł/g, "l")
    .replace(/[.'\u2018\u2019`\u02bc]/g, "")
    .replace(/[-\u2010-\u2015]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/** The normalized name, computed once per item so a key press does not redo every name. */
function keyOf(item: { readonly name: string }): NameKey {
  const known = keys.get(item);
  if (known !== undefined) return known;
  const words = normalizeForSearch(item.name);
  const key = { words, squashed: words.replace(/ /g, "") };
  keys.set(item, key);
  return key;
}

/** Items whose name matches the query, best matches first. An empty query matches everyone. */
export function searchNames<T extends { readonly name: string }>(
  items: readonly T[],
  query: string,
): T[] {
  const terms = normalizeForSearch(query).split(" ").filter((term) => term !== "");
  if (terms.length === 0) return [...items];
  const whole = terms.join(" ");
  const letters = terms.join("");
  const ranked: { item: T; rank: number }[] = [];
  for (const item of items) {
    const key = keyOf(item);
    const byWords = terms.every((term) => startsAWord(key.words, term));
    if (!byWords && !key.squashed.startsWith(letters)) continue;
    ranked.push({ item, rank: rankOf(key.words, whole) });
  }
  // Array.prototype.sort is stable, so equal ranks keep the list's own order.
  ranked.sort((a, b) => b.rank - a.rank);
  return ranked.map((entry) => entry.item);
}

function startsAWord(words: string, term: string): boolean {
  return words.startsWith(term) || words.includes(` ${term}`);
}

/** 3 for the whole name, 2 for a name that starts with the search, 1 for any other match. */
function rankOf(words: string, whole: string): number {
  if (words === whole) return 3;
  return words.startsWith(whole) ? 2 : 1;
}
