"use client";

import { useId, useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";

import { plain, signed, span } from "@/components/ui/format";
import { RangeMark } from "@/components/ui/RangeMark";
import { useWidth } from "@/components/charts/useWidth";
import { TableSwitch } from "@/components/charts/TableSwitch";
import { linearScale, niceTicks } from "@/components/charts/scale";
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
}

/** The words for one margin: who won, by how much. A zero margin is said as level. */
export function marginWords(margin: number, homeName: string, awayName: string): string {
  if (margin === 0) return "Level, no margin";
  const points = Math.abs(margin);
  const who = margin > 0 ? homeName : awayName;
  return `${who} win by ${plain(points, 0)} ${points === 1 ? "point" : "points"}`;
}

/**
 * Games per final margin. Home wins are green, away wins the second colour, and the bars are
 * labelled by name so the colour is never the only clue. Hover and the arrow keys read one bar out.
 */
export function MarginHistogram({ margins, homeName, awayName, margin }: MarginHistogramProps) {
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
  const perPoint = width / (domain[1] - domain[0]);
  const barWidth = Math.max(1, perPoint - 2);
  // A level game (margin 0, after the last overtime) is half a win for each side.
  const sideGames = (test: (margin: number) => boolean): number =>
    sorted.filter((entry) => test(entry.margin)).reduce((sum, entry) => sum + entry.games, 0);
  const levelGames = sideGames((m) => m === 0);
  const homeWins = sideGames((m) => m > 0) + levelGames / 2;
  const awayWins = sideGames((m) => m < 0) + levelGames / 2;
  const share = (count: number): string => `${plain((count / Math.max(1, games)) * 100, 0)}%`;
  const activeEntry = active === null ? null : (sorted[active] ?? null);

  const nearest = (target: number): number => {
    let best = 0;
    sorted.forEach((entry, index) => {
      if (Math.abs(entry.margin - target) < Math.abs((sorted[best]?.margin ?? 0) - target)) {
        best = index;
      }
    });
    return best;
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>): void => {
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
    setActive(target);
  };

  const summary =
    `${plain(games, 0)} simulated games. ${homeName} won ${share(homeWins)} and ${awayName} won ` +
    `${share(awayWins)}. The average margin is ${signed(margin.point)} points, and the middle 95% ` +
    `of games fall between ${span(margin.lo, margin.hi, signed)}.`;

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
                  <td className={styles.num}>{plain(entry.games, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div className={styles.labels} aria-hidden="true">
            <span className={styles.label}>
              <span className={styles.swatchAway} />
              {`${awayName} win`}
            </span>
            <span className={styles.label}>
              <span className={styles.swatchHome} />
              {`${homeName} win`}
            </span>
          </div>
          <div
            ref={plotRef}
            className={styles.plot}
            role="group"
            tabIndex={0}
            aria-label="Games by final margin. Use the arrow keys to read out one bar at a time."
            aria-describedby={readoutId}
            onPointerMove={onPointerMove}
            onPointerLeave={() => setActive(null)}
            onKeyDown={onKeyDown}
          >
            <svg width={width} height={HEIGHT} viewBox={`0 0 ${width} ${HEIGHT}`} aria-hidden="true" focusable="false">
              <line className={styles.zero} x1={x(0)} x2={x(0)} y1={0} y2={HEIGHT} />
              {sorted.map((entry, index) => {
                const barHeight = (entry.games / most) * (HEIGHT - 8);
                const tone =
                  entry.margin === 0 ? styles.level : entry.margin > 0 ? styles.home : styles.away;
                return (
                  <rect
                    key={entry.margin}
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
          <div className={styles.estimate}>
            <p className={styles.estimateLabel}>Average and middle 95% of games</p>
            <RangeMark estimate={margin} domain={domain} format={(v) => signed(v)} reference={0} />
          </div>
          <p id={readoutId} className={styles.readout} aria-live="polite">
            {activeEntry === null
              ? "Move over a bar or use the arrow keys to read it out."
              : `${marginWords(activeEntry.margin, homeName, awayName)}: ${plain(activeEntry.games, 0)} games`}
          </p>
        </>
      )}
    </figure>
  );
}
