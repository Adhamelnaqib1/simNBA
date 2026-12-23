"use client";

import { useId, useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";

import { count, signed, span } from "@/components/ui/format";
import { RangeMark } from "@/components/ui/RangeMark";
import { useWidth } from "@/components/charts/useWidth";
import { TableSwitch } from "@/components/charts/TableSwitch";
import { linearScale, niceTicks } from "@/components/charts/scale";
import { homeAwayShares } from "@/components/charts/shares";
import type { Estimate } from "@/lib/results/types";

import styles from "./MarginHistogram.module.css";

const HEIGHT = 200;
const DEFAULT_WIDTH = 640;

export interface MarginCount {
  /** Home points minus away points. */
  readonly margin: number;
  readonly games: number;
}

export interface MarginHistogramProps {
  readonly margins: readonly MarginCount[];
  readonly homeName: string;
  readonly awayName: string;
  /** Average margin and the middle 95% of games. */
  readonly margin: Estimate;
  /** The share of games the home team won, with its range. */
  readonly homeWins: Estimate;
}

/** The words for one margin: who won, by how much. A zero margin is said as level. */
export function marginWords(margin: number, homeName: string, awayName: string): string {
  if (margin === 0) return "Level, no margin";
  const points = Math.abs(margin);
  const who = margin > 0 ? homeName : awayName;
  return `${who} win by ${count(points)} ${points === 1 ? "point" : "points"}`;
}

/** Which side a margin belongs to, for its colour: a level game is neither side. */
function signOf(margin: number): "home" | "away" | "level" {
  if (margin > 0) return "home";
  if (margin < 0) return "away";
  return "level";
}

/**
 * Games per final margin. Home wins are green, away wins the second colour and a level game
 * neutral, and each side is labelled by name so the colour is never the only clue. Pointing,
 * tapping and the arrow keys read one bar out.
 */
export function MarginHistogram({
  margins,
  homeName,
  awayName,
  margin,
  homeWins,
}: MarginHistogramProps) {
  const [plotRef, width] = useWidth<HTMLDivElement>(DEFAULT_WIDTH);
  const [showTable, setShowTable] = useState(false);
  const [active, setActive] = useState<number | null>(null);
  const readoutId = useId();
  const sorted = useMemo(() => [...margins].sort((a, b) => a.margin - b.margin), [margins]);
  const lowest = sorted[0]?.margin ?? 0;
  const highest = sorted[sorted.length - 1]?.margin ?? 0;
  const domain: [number, number] = [Math.min(lowest, 0) - 0.5, Math.max(highest, 0) + 0.5];
  const x = linearScale(domain, [0, width]);
  const ticks = niceTicks(domain, 4);
  const games = sorted.reduce((sum, entry) => sum + entry.games, 0);
  const most = Math.max(1, ...sorted.map((entry) => entry.games));
  const barWidth = Math.max(1, width / (domain[1] - domain[0]) - 2);
  const homeGames = sorted.filter((entry) => entry.margin > 0).reduce((s, e) => s + e.games, 0);
  const awayGames = sorted.filter((entry) => entry.margin < 0).reduce((s, e) => s + e.games, 0);
  const shares = homeAwayShares(homeWins.point);
  const activeEntry = active === null ? null : (sorted[active] ?? null);

  /** The index of the margin nearest a target, among the margins that have games. */
  const nearest = (target: number): number => {
    let best = 0;
    sorted.forEach((entry, index) => {
      if (Math.abs(entry.margin - target) < Math.abs((sorted[best]?.margin ?? 0) - target)) {
        best = index;
      }
    });
    return best;
  };

  const readAt = (event: PointerEvent<HTMLDivElement>): void => {
    const box = event.currentTarget.getBoundingClientRect();
    const fraction = (event.clientX - box.left) / Math.max(1, width);
    setActive(nearest(domain[0] + fraction * (domain[1] - domain[0])));
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === "Escape") {
      setActive(null);
      return;
    }
    const last = sorted.length - 1;
    const current = active ?? nearest(margin.point);
    const moves: Record<string, number> = {
      ArrowRight: Math.min(last, current + 1),
      ArrowUp: Math.min(last, current + 1),
      ArrowLeft: Math.max(0, current - 1),
      ArrowDown: Math.max(0, current - 1),
      Home: 0,
      End: last,
    };
    const target = moves[event.key];
    if (target === undefined) return;
    event.preventDefault();
    // The first press reads the bar nearest the average; the next presses walk from there.
    setActive(active === null ? nearest(margin.point) : target);
  };

  const summary =
    `${count(games)} simulated games. ${homeName} won ${shares.home} and ${awayName} won ` +
    `${shares.away}. The average margin is ${signed(margin.point)} points, and the middle 95% ` +
    `of games fall between ${signed(margin.lo)} and ${signed(margin.hi)}.`;

  return (
    <figure className={styles.figure}>
      <figcaption className={styles.caption}>
        <p>{summary}</p>
        <TableSwitch isSelected={showTable} onChange={setShowTable} />
      </figcaption>
      {showTable ? (
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <caption className={styles.tableCaption}>Games by final margin</caption>
            <thead>
              <tr>
                <th scope="col">Final margin</th>
                <th scope="col" className={styles.num}>
                  Games
                </th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((entry) => (
                <tr key={entry.margin}>
                  <th scope="row">{marginWords(entry.margin, homeName, awayName)}</th>
                  <td className={styles.num}>{count(entry.games)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div className={styles.labels} aria-hidden="true">
            <div className={styles.side}>
              {awayGames > 0 ? (
                <span className={styles.label}>
                  <span className={styles.swatchAway} />
                  {`${awayName} win`}
                </span>
              ) : null}
            </div>
            <div className={styles.sideRight}>
              {homeGames > 0 ? (
                <span className={styles.label}>
                  <span className={styles.swatchHome} />
                  {`${homeName} win`}
                </span>
              ) : null}
            </div>
          </div>
          <div
            ref={plotRef}
            className={styles.plot}
            role="group"
            tabIndex={0}
            aria-label="Games by final margin. Use the arrow keys to read out one bar at a time."
            aria-describedby={readoutId}
            onPointerDown={readAt}
            onPointerMove={(event) => {
              if (event.pointerType === "mouse") readAt(event);
            }}
            onPointerLeave={(event) => {
              if (event.pointerType === "mouse") setActive(null);
            }}
            onKeyDown={onKeyDown}
          >
            <svg
              width={width}
              height={HEIGHT}
              viewBox={`0 0 ${width} ${HEIGHT}`}
              aria-hidden="true"
              focusable="false"
            >
              <line className={styles.zero} x1={x(0)} x2={x(0)} y1={0} y2={HEIGHT} />
              {sorted.map((entry, index) => {
                const barHeight = (entry.games / most) * (HEIGHT - 8);
                const sign = signOf(entry.margin);
                const tone =
                  sign === "level" ? styles.level : sign === "home" ? styles.home : styles.away;
                return (
                  <rect
                    key={entry.margin}
                    data-sign={sign}
                    className={`${tone} ${index === active ? styles.picked : ""}`}
                    x={x(entry.margin) - barWidth / 2}
                    y={HEIGHT - barHeight}
                    width={barWidth}
                    height={barHeight}
                  />
                );
              })}
            </svg>
          </div>
          <div className={styles.axis} aria-hidden="true">
            {ticks.map((tick) => (
              <span key={tick} className={styles.tick} style={{ left: `${(x(tick) / width) * 100}%` }}>
                {signed(tick, 0)}
              </span>
            ))}
          </div>
          <div className={styles.range}>
            <p className={styles.rangeLabel}>
              {`Middle 95% of games: ${span(margin.lo, margin.hi, signed)}`}
            </p>
            <RangeMark
              estimate={margin}
              domain={domain}
              format={signed}
              reference={0}
              showEnds={false}
              srText={`Average ${signed(margin.point)}, middle 95% of games between ${signed(margin.lo)} and ${signed(margin.hi)}`}
              fill
            />
          </div>
          <p id={readoutId} className={styles.readout} aria-live="polite">
            {activeEntry === null
              ? "Point at a bar, tap it, or use the arrow keys."
              : `${marginWords(activeEntry.margin, homeName, awayName)}: ${count(activeEntry.games)} games`}
          </p>
        </>
      )}
    </figure>
  );
}
