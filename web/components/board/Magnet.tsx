"use client";

import styles from "./board.module.css";
import { useBoardContext } from "./context";
import { cx } from "./cx";
import { dropLabel, magnetLabel } from "./labels";
import { MagnetFace, tagText } from "./MagnetFace";
import type { Look } from "./MagnetFace";
import { placePhrase } from "./spots";
import type { TagSide } from "./spots";
import type { BoardPlayer, Place, Zone } from "./types";

const PICKED_HINT = "Tap a place to move here, or tap again to put back.";

interface Props {
  player: BoardPlayer;
  zone: Zone;
  index: number;
  /** Which side a court name hangs from. */
  align?: TagSide;
}

/**
 * Brings a focused magnet fully into view inside its tray, a row that scrolls sideways. Only what
 * is needed scrolls: "nearest" keeps the page from jumping, and reduced motion makes it instant.
 */
function revealInTray(element: HTMLElement): void {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  element.scrollIntoView({ block: "nearest", inline: "nearest", behavior: reduce ? "instant" : "smooth" });
}

/**
 * Only a keyboard focus brings a magnet into view. A press focuses it too, and a tray that moved
 * under the finger would move the very magnet being pressed.
 */
function revealOnKeyboardFocus(element: HTMLElement): void {
  if (element.matches(":focus-visible")) revealInTray(element);
}

/**
 * A player on a place. Shows the position on the disc, or a dashed disc when unrated. While this
 * player is being dragged, the disc is drawn in the drag layer and this place shows an empty ring.
 */
export function Magnet({ player, zone, index, align = "centre" }: Props) {
  const ctx = useBoardContext();
  const place: Place = { zone: zone.id, index };
  const tray = zone.kind === "tray";
  const look: Look = { tray };
  const isPicked = ctx.picked === player.id;
  const lifted = ctx.drag.kind === "dragging" && ctx.drag.playerId === player.id;
  const underDrop = ctx.over?.zone === zone.id && ctx.over.index === index;
  const mover = ctx.picked === null || isPicked ? null : (ctx.players.get(ctx.picked) ?? null);
  const phrase = placePhrase(zone, index, ctx.multi);
  const label = isPicked
    ? magnetLabel(player, `on ${phrase}`, PICKED_HINT)
    : mover
      ? dropLabel(zone, index, ctx.multi, mover.name, player.name)
      : magnetLabel(player, `on ${phrase}`, ctx.hint);

  return (
    <button
      type="button"
      className={cx(styles.magnet, tray ? styles.bench : styles.courtMagnet, isPicked && styles.picked, underDrop && styles.underDrop)}
      aria-pressed={isPicked}
      data-player={player.id}
      onClick={(event) => ctx.activateMagnet(player.id, place, event.detail)}
      onPointerDown={(event) => ctx.press(player, event)}
      onPointerMove={ctx.track}
      onPointerUp={ctx.release}
      onPointerCancel={ctx.cancel}
      onLostPointerCapture={ctx.cancel}
      onFocus={tray ? (event) => revealOnKeyboardFocus(event.currentTarget) : undefined}
    >
      {/* The name a screen reader says. The visible letters and tag are hidden from it: the visible
          text is not a substring of the full name, so an aria-label would not match what is seen. */}
      <span className={styles.srOnly}>{label}</span>
      <MagnetFace
        player={player}
        tag={tagText(player, ctx.tags, look)}
        align={tray ? "centre" : align}
        lifted={lifted}
      />
    </button>
  );
}
