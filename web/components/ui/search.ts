/**
 * Player search. A name matches when every word typed is the start of some word in it, in any
 * order. Case, accents, apostrophes and hyphens do not count: a hyphen is a space, an apostrophe
 * is nothing, so "nunez-ruiz" and "oneale" find "Mateo Ñúñez-Ruiz" and "Ja'Len O'Neale".
 */

const normalized = new WeakMap<object, string>();

/** Lower case, accents removed, hyphens as spaces, apostrophes dropped. */
export function normalizeForSearch(text: string): string {
  return text
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/['\u2019`]/g, "")
    .replace(/[-\u2010-\u2015]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/** The normalized name, computed once per item so a key press does not redo every name. */
function nameKey(item: { readonly name: string }): string {
  const known = normalized.get(item);
  if (known !== undefined) return known;
  const key = normalizeForSearch(item.name);
  normalized.set(item, key);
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
  const ranked: { item: T; rank: number }[] = [];
  for (const item of items) {
    const key = nameKey(item);
    if (!terms.every((term) => startsAWord(key, term))) continue;
    ranked.push({ item, rank: rankOf(key, whole) });
  }
  // Array.prototype.sort is stable, so equal ranks keep the list's own order.
  ranked.sort((a, b) => b.rank - a.rank);
  return ranked.map((entry) => entry.item);
}

function startsAWord(key: string, term: string): boolean {
  return key.startsWith(term) || key.includes(` ${term}`);
}

/** 3 for the whole name, 2 for a name that starts with the search, 1 for any other match. */
function rankOf(key: string, whole: string): number {
  if (key === whole) return 3;
  return key.startsWith(whole) ? 2 : 1;
}
