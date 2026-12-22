"use client";

import type { CSSProperties } from "react";

import styles from "./board.module.css";
import { useBoardContext } from "./context";
import { cx } from "./cx";
import { cutText, dropLabel, magnetLabel, positionText } from "./labels";
import { placePhrase } from "./spots";
import type { BoardPlayer, Place, Zone } from "./types";

// Tags are cut so that the nearest two tags on a board never touch at 320px.
const COURT_TAG_LIMIT = 12;
const SMALL_COURT_TAG_LIMIT = 10;
const TRAY_TAG_LIMIT = 16;
const TAP_HINT = "Tap to pick up.";
const PICKED_HINT = "Picked up. Tap a place to move here, or tap again to put back.";

interface Props {
  player: BoardPlayer;
  zone: Zone;
  index: number;
  /** A court magnet on a small board is drawn smaller. */
  small?: boolean;
}

/** A player on a place. Shows the position on the disc, or an empty dashed disc when unrated. */
export function Magnet({ player, zone, index, small = false }: Props) {
  const ctx = useBoardContext();
  const place: Place = { zone: zone.id, index };
  const tray = zone.kind === "tray";
  const isPicked = ctx.picked === player.id;
  const dragging = ctx.drag?.playerId === player.id ? ctx.drag : null;
  const mover = ctx.picked === null || isPicked ? null : (ctx.players.get(ctx.picked) ?? null);
  const phrase = placePhrase(zone.kind, zone.label, index);
  const tag = cutText(
    ctx.tags.get(player.id) ?? player.name,
    tray ? TRAY_TAG_LIMIT : small ? SMALL_COURT_TAG_LIMIT : COURT_TAG_LIMIT,
  );
  const label = isPicked
    ? magnetLabel(player, `on ${phrase}`, PICKED_HINT)
    : mover
      ? dropLabel(zone.kind, zone.label, index, mover.name, player.name)
      : magnetLabel(player, `on ${phrase}`, TAP_HINT);
  const position = positionText(player.pos);
  const letters = player.rated ? position.text : "";
  const style: CSSProperties | undefined = dragging
    ? { transform: `translate3d(${dragging.dx}px, ${dragging.dy}px, 0) scale(${dragging.settling ? 1 : 1.06})` }
    : undefined;

  return (
    <button
      type="button"
      className={cx(
        styles.magnet,
        tray ? styles.bench : styles.courtMagnet,
        small && styles.small,
        isPicked && styles.picked,
        dragging && !dragging.settling && styles.dragging,
        dragging?.settling && styles.settling,
      )}
      style={style}
      aria-pressed={isPicked}
      title={player.name}
      data-player={player.id}
      onClick={() => ctx.activateMagnet(player.id, place)}
      onPointerDown={(event) => ctx.press(player.id, event)}
      onPointerMove={ctx.track}
      onPointerUp={ctx.release}
      onPointerCancel={ctx.cancel}
    >
      {/* The name a screen reader says. The visible letters and tag are hidden from it: the visible
          text is not a substring of the full name, so an aria-label would not match what is seen. */}
      <span className={styles.srOnly}>{label}</span>
      <span
        className={cx(
          styles.disc,
          position.two && styles.two,
          !player.rated && styles.unrated,
        )}
        aria-hidden="true"
      >
        {letters}
      </span>
      <span className={styles.tag} aria-hidden="true">
        {tag}
      </span>
      {tray && !player.rated ? (
        <span className={styles.norating} aria-hidden="true">
          no rating
        </span>
      ) : null}
    </button>
  );
}
