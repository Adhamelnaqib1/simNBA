/**
 * How far a tray's magnets reach, read from the page. Offsets are taken from the tray's own layout
 * (not its scroll position), so they stay the same while the tray scrolls.
 */

/** The right edge of the furthest item, in px from the tray's padding edge. */
export function farthestEnd(tray: HTMLElement, includeEndPlace: boolean): number {
  let end = 0;
  for (const item of tray.querySelectorAll<HTMLElement>(":scope > li")) {
    // The end place is in the row but hidden while no magnet is in the air: it is not content then.
    if (item.dataset.end !== undefined && !includeEndPlace) continue;
    end = Math.max(end, item.offsetLeft + item.offsetWidth);
  }
  return end;
}

/** The space after the last item, which the tray's own padding gives. */
export function endPadding(tray: HTMLElement): number {
  return parseFloat(getComputedStyle(tray).paddingRight);
}

/** True when the items reach past the visible width, so the tray scrolls sideways. */
export function needsScroll(end: number, padding: number, visibleWidth: number): boolean {
  return end + padding > visibleWidth;
}

/** True when an item lies past the visible right edge at this scroll position. */
export function hasMoreAfter(end: number, padding: number, scrollLeft: number, visibleWidth: number): boolean {
  return end + padding > scrollLeft + visibleWidth + 1;
}
