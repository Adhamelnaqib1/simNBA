import { useLayoutEffect, useRef, useState } from "react";
import { Button } from "react-aria-components";

import styles from "./board.module.css";
import { pickedName, unknownPlayer, useBoardContext } from "./context";
import { cx } from "./cx";
import { emptyPlaceLabel } from "./labels";
import { Magnet } from "./Magnet";
import { endPadding, farthestEnd, hasMoreAfter, trayLayout, type TrayLayout } from "./trayFit";
import type { Zone } from "./types";

/** The tray's full width with its names whole, and with them cut. Each state is set in turn, then put back. */
function measureWidths(list: HTMLElement): { whole: number; cut: number } {
  const shown = list.getAttribute("data-layout");
  const contentWidth = () => farthestEnd(list) + endPadding(list);
  list.setAttribute("data-layout", "plain");
  const whole = contentWidth();
  list.setAttribute("data-layout", "cut");
  const cut = contentWidth();
  list.setAttribute("data-layout", shown ?? "plain");
  return { whole, cut };
}

/** A press scrolls by the visible width less one disc. Reduced motion jumps instead of animating. */
function pressMore(list: HTMLElement): void {
  const disc = list.querySelector<HTMLElement>("[data-player] [data-disc]");
  if (disc === null) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  list.scrollBy({ left: list.clientWidth - disc.offsetWidth, behavior: reduced ? "auto" : "smooth" });
}

interface Props {
  zone: Zone;
  /** Said when the tray holds nobody. */
  emptyText: string;
  /** Shows the zone's name above the tray. Hidden by default; it stays the name for screen readers. */
  showLabel?: boolean;
}

/** A list of magnets, in order. Dropping on a magnet inserts before it; the end slot appends. */
export function Tray({ zone, emptyText, showLabel = false }: Props) {
  const ctx = useBoardContext();
  const list = ctx.placement[zone.id] ?? [];
  const over = ctx.over;
  const mover = pickedName(ctx);
  const wellRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  // Whole names, cut names, or cut names beside a button: set by the widths alone (see trayLayout).
  const [layout, setLayout] = useState<TrayLayout>("plain");
  // The button is hidden (not removed) at the end, so the gutter does not jump.
  const [more, setMore] = useState(false);

  useLayoutEffect(() => {
    const well = wellRef.current;
    const listEl = listRef.current;
    if (well === null || listEl === null) return;
    const measure = () => {
      const { whole, cut } = measureWidths(listEl);
      setLayout(trayLayout(well.clientWidth, whole, cut));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(well);
    observer.observe(listEl);
    return () => observer.disconnect();
  }, [ctx.placement, ctx.players, ctx.tags]);

  useLayoutEffect(() => {
    const listEl = listRef.current;
    if (listEl === null || layout !== "scroll") return;
    const measure = () => {
      setMore(hasMoreAfter(farthestEnd(listEl), endPadding(listEl), listEl.scrollLeft, listEl.clientWidth));
    };
    measure();
    listEl.addEventListener("scroll", measure, { passive: true });
    const observer = new ResizeObserver(measure);
    observer.observe(listEl);
    return () => {
      listEl.removeEventListener("scroll", measure);
      observer.disconnect();
    };
  }, [layout, ctx.placement, ctx.players, ctx.tags]);

  return (
    <div className={styles.trayWrap}>
      <p className={showLabel ? styles.caption : styles.srOnly}>{zone.label}</p>
      <div ref={wellRef} className={styles.trayBox}>
        <ul
          ref={listRef}
          className={styles.tray}
          aria-label={zone.label}
          data-tray={zone.id}
          data-layout={layout}
        >
          {list.length === 0 ? <li className={styles.emptyText}>{emptyText}</li> : null}
          {list.map((playerId, index) => {
            if (playerId === null) return null;
            const isOver = over?.zone === zone.id && over.index === index;
            return (
              <li
                key={playerId}
                className={styles.item}
                data-zone={zone.id}
                data-index={index}
                data-kind="tray"
                data-over={isOver ? "" : undefined}
              >
                <Magnet player={ctx.players.get(playerId) ?? unknownPlayer(playerId)} zone={zone} index={index} />
              </li>
            );
          })}
          {/* Always in the row, hidden when no magnet is in the air: a row that grew when a drag began
              would push the end place out of sight on a scrolled bench, and it could not be dropped on. */}
          <li
            className={styles.item}
            data-zone={zone.id}
            data-index={list.length}
            data-kind="tray"
            data-end=""
            data-over={over?.zone === zone.id && over.index === list.length ? "" : undefined}
          >
            <button
              type="button"
              className={cx(styles.endSlot, ctx.picked === null && ctx.drag.kind === "idle" && styles.endIdle)}
              aria-label={emptyPlaceLabel(zone, list.length, ctx.multi, mover)}
              data-disc
              onClick={() => ctx.activatePlace({ zone: zone.id, index: list.length })}
            />
          </li>
        </ul>
        {layout === "scroll" ? (
          <Button
            className={cx(styles.more, !more && styles.moreHidden)}
            aria-label={`Show more players on ${zone.label}`}
            excludeFromTabOrder
            preventFocusOnPress
            data-more=""
            onPress={() => {
              const listEl = listRef.current;
              if (listEl !== null) pressMore(listEl);
            }}
          >
            <svg viewBox="0 0 12 12" width="12" height="12" focusable="false" aria-hidden="true">
              <path d="M4 2l4 4-4 4" />
            </svg>
          </Button>
        ) : null}
      </div>
    </div>
  );
}
