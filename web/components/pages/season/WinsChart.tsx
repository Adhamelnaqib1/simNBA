"use client";

import { useId, useState, type KeyboardEvent, type PointerEvent } from "react";

import { TableSwitch } from "@/components/charts/TableSwitch";
import { useWidth } from "@/components/charts/useWidth";
import { count, plain } from "@/components/ui/format";
import { type WinBar, averageX as averagePosition, axisStep } from "@/components/pages/season/seasonTable";

import styles from "./WinsChart.module.css";

const HEIGHT = 180;
const DEFAULT_WIDTH = 640;

export interface WinsChartProps {
  /** Every win total from 0 to the games, with its simulated seasons (0 where none had it). */
  readonly bars: readonly WinBar[];
  /** The team's name, for the words that say whose wins these are. */
  readonly teamName: string;
  /** The average wins, marked by a dashed line over the bars. */
  readonly average: number;
}

/** The words for one bar: its win total and how many seasons had it. */
function barWords(bar: WinBar): string {
  return `${count(bar.wins)} ${bar.wins === 1 ? "win" : "wins"}: ${count(bar.seasons)} ${bar.seasons === 1 ? "season" : "seasons"}`;
}

/**
 * Simulated seasons per win total: a bar for each total, the taller the more seasons, with the
 * average marked by a dashed line. The same numbers are in a table behind the switch. A press or a
 * tap reads out one bar, and the arrow keys move from bar to bar, as the margin chart does.
 */
export function WinsChart({ bars, teamName, average }: WinsChartProps) {
  const [plotRef, width] = useWidth<HTMLDivElement>(DEFAULT_WIDTH);
  const [showTable, setShowTable] = useState(false);
  const [active, setActive] = useState<number | null>(null);
  const readoutId = useId();
  const most = Math.max(1, ...bars.map((bar) => bar.seasons));
  const slot = bars.length === 0 ? 0 : width / bars.length;
  const barWidth = Math.max(1, slot - 2);
  const activeBar = active === null ? null : (bars[active] ?? null);
  const summary = `${teamName}: simulated seasons by wins.`;
  const shown = bars.filter((bar) => bar.seasons > 0);
  const first = bars[0]?.wins ?? 0;
  // A bar's centre is at its win total, so the average is drawn at its own place between the centres.
  const averageX = Math.min(width, Math.max(0, averagePosition(average, first, slot)));
  const step = axisStep(bars);
  const readAt = (event: PointerEvent<HTMLDivElement>): void => {
    const box = event.currentTarget.getBoundingClientRect();
    setActive(Math.min(bars.length - 1, Math.max(0, Math.floor((event.clientX - box.left) / slot))));
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === "Escape") {
      setActive(null);
      return;
    }
    const last = bars.length - 1;
    const current = active ?? 0;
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
    setActive(active === null ? 0 : target);
  };

  return (
    <figure className={styles.figure}>
      <figcaption className={styles.caption}>
        <p>{summary}</p>
        <p>{`The dashed line marks the average, ${plain(average, 1)} wins.`}</p>
        <TableSwitch isSelected={showTable} onChange={setShowTable} />
      </figcaption>
      {showTable ? (
        <div className={styles.tableWrap} role="region" tabIndex={0} aria-label={`Simulated seasons by wins, ${teamName}`}>
          <table className={styles.table}>
            <caption className={styles.tableCaption}>{`Simulated seasons by wins, ${teamName}`}</caption>
            <thead>
              <tr>
                <th scope="col">Wins</th>
                <th scope="col" className={styles.num}>
                  Seasons
                </th>
              </tr>
            </thead>
            <tbody>
              {shown.map((bar) => (
                <tr key={bar.wins}>
                  <th scope="row">{count(bar.wins)}</th>
                  <td className={styles.num}>{count(bar.seasons)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div
            ref={plotRef}
            className={styles.plot}
            role="group"
            tabIndex={0}
            aria-label={`${summary} Use the arrow keys to read out one bar at a time.`}
            aria-describedby={readoutId}
            onKeyDown={onKeyDown}
            onPointerDown={readAt}
          >
            <svg width={width} height={HEIGHT} viewBox={`0 0 ${width} ${HEIGHT}`} aria-hidden="true" focusable="false">
              {bars.map((bar, index) => {
                const height = (bar.seasons / most) * (HEIGHT - 8);
                return (
                  <rect
                    key={bar.wins}
                    className={index === active ? `${styles.bar} ${styles.picked}` : styles.bar}
                    x={index * slot + (slot - barWidth) / 2}
                    y={HEIGHT - height}
                    width={barWidth}
                    height={height}
                  />
                );
              })}
              {bars.length === 0 ? null : (
                <line className={styles.average} x1={averageX} x2={averageX} y1={0} y2={HEIGHT} />
              )}
            </svg>
          </div>
          <div className={styles.axis} aria-hidden="true">
            {bars.map((bar, index) =>
              bar.wins % step === 0 ? (
                <span key={bar.wins} className={styles.tick} style={{ left: `${(index + 0.5) * slot}px` }}>
                  {count(bar.wins)}
                </span>
              ) : null,
            )}
          </div>
          <p className={styles.axisName} aria-hidden="true">
            Wins
          </p>
          <p id={readoutId} className={styles.readout} aria-live="polite">
            {activeBar === null ? "Point at a bar, tap it, or use the arrow keys." : barWords(activeBar)}
          </p>
        </>
      )}
    </figure>
  );
}
