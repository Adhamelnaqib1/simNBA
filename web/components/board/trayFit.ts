/**
 * How far a tray's magnets reach, read from the page. Offsets are taken from the tray's own layout
 * (not its scroll position), so they stay the same while the tray scrolls.
 */

/** How a tray is drawn: whole names, names cut to 16 characters, or cut names beside a button. */
export type TrayLayout = "plain" | "cut" | "scroll";

/**
 * The right edge of the furthest item, in px from the tray's padding edge. The end place always
 * counts, idle or in a drag: it keeps its room in the row, so the layout never depends on a drag.
 */
export function farthestEnd(tray: HTMLElement): number {
  let end = 0;
  for (const item of tray.querySelectorAll<HTMLElement>(":scope > li")) {
    end = Math.max(end, item.offsetLeft + item.offsetWidth);
  }
  return end;
}

/** The space after the last item, which the tray's own padding gives. */
export function endPadding(tray: HTMLElement): number {
  return parseFloat(getComputedStyle(tray).paddingRight);
}

/**
 * The state of a tray, from widths only. `room` is the well's inner width, `whole` and `cut` are the
 * tray's full width with whole names and with names cut at 16 characters (both with the end padding).
 */
export function trayLayout(room: number, whole: number, cut: number): TrayLayout {
  if (whole <= room) return "plain";
  if (cut <= room) return "cut";
  return "scroll";
}

/** True when an item lies past the visible right edge at this scroll position. */
export function hasMoreAfter(end: number, padding: number, scrollLeft: number, visibleWidth: number): boolean {
  return end + padding > scrollLeft + visibleWidth + 1;
}
