"use client";

import styles from "./board.module.css";
import { pickedName, unknownPlayer, useBoardContext } from "./context";
import { cx } from "./cx";
import { emptyPlaceLabel } from "./labels";
import { Magnet } from "./Magnet";
import type { Zone } from "./types";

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

  return (
    <div className={styles.trayWrap}>
      <p className={showLabel ? styles.caption : styles.srOnly}>{zone.label}</p>
      <ul className={styles.tray} aria-label={zone.label} data-tray={zone.id}>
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
    </div>
  );
}
