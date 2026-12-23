"use client";

import type { CSSProperties } from "react";
import { Button as AriaButton } from "react-aria-components";

import { FIVE_SPOTS, COURT_HEIGHT, COURT_WIDTH } from "@/components/board/spots";
import type { BoardPlayer } from "@/components/board/types";
import type { Position } from "@/lib/data/types";

import styles from "./SwapPage.module.css";

export interface SwapCourtProps {
  /** The five places: a player's id, or null for an empty place. */
  readonly floor: readonly (number | null)[];
  /** The place of the player going out, drawn as an empty ring (null when nobody goes out). */
  readonly ringAt: number | null;
  readonly players: ReadonlyMap<number, BoardPlayer>;
  readonly onChoose: (playerId: number) => void;
  readonly onRing: () => void;
}

function placeStyle(index: number): CSSProperties {
  const spot = FIVE_SPOTS[index];
  if (spot === undefined) return {};
  return {
    left: `${(spot.x / COURT_WIDTH) * 100}%`,
    top: `${(spot.y / COURT_HEIGHT) * 100}%`,
  };
}

/** The half court with its five places. A player is a button; the place of the player going out is a ring. */
export function SwapCourt({ floor, ringAt, players, onChoose, onRing }: SwapCourtProps) {
  return (
    <div className={styles.court}>
      <svg
        className={styles.drawing}
        viewBox={`0 0 ${COURT_WIDTH} ${COURT_HEIGHT}`}
        preserveAspectRatio="none"
        aria-hidden="true"
        focusable="false"
      >
        <rect className={styles.wood} width={COURT_WIDTH} height={COURT_HEIGHT} />
        <rect className={styles.lines} x="170" y="0" width="160" height="190" />
        <circle className={styles.lines} cx="250" cy="190" r="60" />
        <path className={styles.lines} d="M30 0V140A237.5 237.5 0 0 0 470 140V0" />
        <circle className={styles.rim} cx="250" cy="52.5" r="7.5" />
      </svg>
      {floor.map((playerId, index) => {
        if (playerId === null) {
          if (index !== ringAt) return null;
          return (
            <AriaButton
              key="ring"
              className={styles.ring}
              style={placeStyle(index)}
              aria-label="Empty place: choose who comes in"
              onPress={onRing}
            >
              <span className={styles.ringText} aria-hidden="true">
                In
              </span>
            </AriaButton>
          );
        }
        const player = players.get(playerId);
        if (player === undefined) return null;
        return (
          <AriaButton
            key={playerId}
            className={styles.magnet}
            style={placeStyle(index)}
            onPress={() => onChoose(playerId)}
          >
            <span className={styles.disc} aria-hidden="true">
              {positionLetters(player.pos)}
            </span>
            <span className={styles.tag}>{player.name}</span>
          </AriaButton>
        );
      })}
    </div>
  );
}

/** The position as the disc shows it, or "none" in words when it is not known. */
export function positionLetters(pos: Position | null): string {
  return pos ?? "none";
}
