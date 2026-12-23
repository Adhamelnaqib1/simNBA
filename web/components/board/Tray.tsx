"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { Button } from "react-aria-components";

import styles from "./board.module.css";
import { pickedName, unknownPlayer, useBoardContext } from "./context";
import { cx } from "./cx";
import { emptyPlaceLabel } from "./labels";
import { Magnet } from "./Magnet";
import { endPadding, farthestEnd, hasMoreAfter, needsScroll } from "./trayFit";
import type { Zone } from "./types";

/**
 * True when the tray would scroll with every name whole and without the button beside it. The cut
 * is taken off for the reading and put back, so the answer does not depend on the cut it decides.
 * The button's width is added back to the list's width: the button must never make a tray scroll.
 */
function wouldScroll(list: HTMLElement, includeEndPlace: boolean, buttonWidth: number): boolean {
  const cutOn = list.hasAttribute("data-cut");
  list.removeAttribute("data-cut");
  const visible = list.clientWidth + buttonWidth;
  const result = needsScroll(farthestEnd(list, includeEndPlace), endPadding(list), visible);
  list.toggleAttribute("data-cut", cutOn);
  return result;
}

/** A press scrolls by the visible width less one disc. Reduced motion jumps instead of animating. */
function pressMore(list: HTMLElement): void {
  const disc = list.querySelector<HTMLElement>("[data-player] [data-disc]");
  if (disc === null) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  list.scrollBy({ left: list.clientWidth - disc.offsetWidth, behavior: reduced ? "auto" : "smooth" });
}

/** A hidden button cannot keep focus, so a focus on it moves to the tray's last player first. */
function leaveMore(list: HTMLElement, more: HTMLElement | null): void {
  if (more === null || document.activeElement !== more) return;
  Array.from(list.querySelectorAll<HTMLElement>("[data-player]")).at(-1)?.focus();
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
  const active = ctx.picked !== null || ctx.drag.kind !== "idle";
  const over = ctx.over;
  const mover = pickedName(ctx);
  const listRef = useRef<HTMLUListElement>(null);
  const moreRef = useRef<HTMLButtonElement>(null);
  // While the tray scrolls, names are cut and a button sits in a gutter beside the list.
  const [scrolls, setScrolls] = useState(false);
  // The button is hidden (not removed) at the end, so the gutter does not jump.
  const [more, setMore] = useState(false);

  useLayoutEffect(() => {
    const listEl = listRef.current;
    if (listEl === null) return;
    const measure = () => {
      const shows = wouldScroll(listEl, active, moreRef.current?.offsetWidth ?? 0);
      if (!shows) leaveMore(listEl, moreRef.current);
      setScrolls(shows);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(listEl);
    return () => observer.disconnect();
  }, [ctx.placement, ctx.players, ctx.tags, active]);

  useLayoutEffect(() => {
    const listEl = listRef.current;
    if (listEl === null) return;
    const measure = () => {
      const reaches = hasMoreAfter(farthestEnd(listEl, active), endPadding(listEl), listEl.scrollLeft, listEl.clientWidth);
      if (!reaches) leaveMore(listEl, moreRef.current);
      setMore(reaches);
    };
    measure();
    listEl.addEventListener("scroll", measure, { passive: true });
    const observer = new ResizeObserver(measure);
    observer.observe(listEl);
    return () => {
      listEl.removeEventListener("scroll", measure);
      observer.disconnect();
    };
  }, [ctx.placement, ctx.players, ctx.tags, active, scrolls]);

  return (
    <div className={styles.trayWrap}>
      <p className={showLabel ? styles.caption : styles.srOnly}>{zone.label}</p>
      <div className={styles.trayBox}>
        <ul
          ref={listRef}
          className={styles.tray}
          aria-label={zone.label}
          data-tray={zone.id}
          data-cut={scrolls ? "" : undefined}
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
              className={cx(styles.endSlot, !active && styles.endIdle)}
              aria-label={emptyPlaceLabel(zone, list.length, ctx.multi, mover)}
              data-disc
              onClick={() => ctx.activatePlace({ zone: zone.id, index: list.length })}
            />
          </li>
        </ul>
        {scrolls ? (
          <Button
            ref={moreRef}
            className={cx(styles.more, !more && styles.moreHidden)}
            aria-label={`Show more players on ${zone.label}`}
            data-more=""
            onPress={() => {
              const listEl = listRef.current;
              if (listEl !== null) pressMore(listEl);
            }}
          >
            ›
          </Button>
        ) : null}
      </div>
    </div>
  );
}
