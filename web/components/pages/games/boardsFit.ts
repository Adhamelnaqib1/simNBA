/**
 * Whether the boards can stay in view beside a long result. They stick only when the whole column,
 * with the gap above it, fits the window: a column taller than the window would hide its own foot.
 */
export function fitsWindow(columnHeight: number, windowHeight: number, top: number): boolean {
  return columnHeight + top <= windowHeight;
}
