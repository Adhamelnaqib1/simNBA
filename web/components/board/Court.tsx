"use client";

import type { CSSProperties, ReactNode } from "react";

import styles from "./board.module.css";
import { pickedName, unknownPlayer, useBoardContext } from "./context";
import { emptyPlaceLabel } from "./labels";
import { Magnet } from "./Magnet";
import { COURT_HEIGHT, COURT_WIDTH, FIVE_SPOTS, tagSide } from "./spots";
import type { BoardPlayer, Zone } from "./types";

interface Props {
  zone: Zone;
  /** Shows the zone's name above the court. Hidden by default; it stays the name for screen readers. */
  showLabel?: boolean;
}

function planks(): ReactNode[] {
  return Array.from({ length: 39 }, (_, i) => (
    <line key={i} x1={(i + 1) * 12.5} x2={(i + 1) * 12.5} y1={0} y2={COURT_HEIGHT} />
  ));
}

/** The half court as drawn in the mockup: maple floor, painted key, white lines, orange rim. */
function Drawing() {
  return (
    <svg
      className={styles.drawing}
      viewBox={`0 0 ${COURT_WIDTH} ${COURT_HEIGHT}`}
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      <rect className={styles.wood} width={COURT_WIDTH} height={COURT_HEIGHT} />
      <g className={styles.plank}>{planks()}</g>
      <rect className={styles.paint} x="170" y="0" width="160" height="190" />
      <g className={styles.lines}>
        <rect x="170" y="0" width="160" height="190" />
        <circle cx="250" cy="190" r="60" />
        <path d="M30 0V140A237.5 237.5 0 0 0 470 140V0" />
        <path d="M210 40V52.5A40 40 0 0 0 290 52.5V40" />
        <line x1="220" x2="280" y1="40" y2="40" />
        <circle className={styles.rim} cx="250" cy="52.5" r="7.5" />
        <path d="M170 70h-7M170 80h-7M170 110h-7M170 140h-7M330 70h7M330 80h7M330 110h7M330 140h7" />
      </g>
    </svg>
  );
}

/** The drawn half court with its places. Each place is a magnet, or an empty ring when no one is there. */
export function Court({ zone, showLabel = false }: Props) {
  const ctx = useBoardContext();
  const list = ctx.placement[zone.id] ?? [];
  const over = ctx.over;
  const mover = pickedName(ctx);

  return (
    <div className={styles.court}>
      <p className={showLabel ? styles.caption : styles.srOnly}>{zone.label}</p>
      <div className={styles.floor} data-court="">
        <Drawing />
        {list.map((playerId, index) => {
          if (FIVE_SPOTS[index] === undefined) return null;
          const style = {
            // In container units, so a name's box can be sized from the same number as its place.
            "--x": `${((FIVE_SPOTS[index]?.x ?? 0) / COURT_WIDTH) * 100}cqi`,
            "--y": `${((FIVE_SPOTS[index]?.y ?? 0) / COURT_HEIGHT) * 100}%`,
          } as CSSProperties;
          const isOver = over?.zone === zone.id && over.index === index;
          const player: BoardPlayer | null =
            playerId === null ? null : (ctx.players.get(playerId) ?? unknownPlayer(playerId));
          return (
            <div
              key={index}
              className={styles.spot}
              style={style}
              data-zone={zone.id}
              data-index={index}
              data-kind="spot"
              data-over={isOver ? "" : undefined}
            >
              {player === null ? (
                <button
                  type="button"
                  className={styles.empty}
                  aria-label={emptyPlaceLabel(zone, index, ctx.multi, mover)}
                  data-disc
                  onClick={() => ctx.activatePlace({ zone: zone.id, index })}
                />
              ) : (
                <Magnet player={player} zone={zone} index={index} align={tagSide(index)} />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

