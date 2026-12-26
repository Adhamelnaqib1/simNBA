import type { Placement } from "@/components/board";

/** Whether two placements hold the same players in the same places, zone by zone. */
export function samePlacement(a: Placement, b: Placement): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  return [...keys].every((k) => {
    const x = a[k] ?? [];
    const y = b[k] ?? [];
    return x.length === y.length && x.every((id, i) => id === y[i]);
  });
}
