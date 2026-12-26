"use client";

import { useId, useState, type KeyboardEvent } from "react";

import { TableSwitch } from "@/components/charts/TableSwitch";
import { useWidth } from "@/components/charts/useWidth";
import { count } from "@/components/ui/format";
import type { WinBar } from "@/components/pages/season/seasonTable";
import { basisLine } from "@/components/pages/season/seasonWords";

import styles from "./WinsChart.module.css";

const HEIGHT = 180;
const DEFAULT_WIDTH = 640;
/** A label under every this many win totals; the first and the last total are always labelled. */
const LABEL_EVERY = 10;

export interface WinsChartProps {
  /** Every win total from 0 to the games, with its simulated seasons (0 where none had it). */
  readonly bars: readonly WinBar[];
  /** The team's name, for the words that say whose wins these are. */
  readonly teamName: string;
  /** The simulated seasons the bars are counted from. */
  readonly seasons: number;
}

/** The words for one bar: its win total and how many seasons had it. */
function barWords(bar: WinBar): string {
  return `${count(bar.wins)} ${bar.wins === 1 ? "win" : "wins"}: ${count(bar.seasons)} ${bar.seasons === 1 ? "season" : "seasons"}`;
}

/**
 * Simulated seasons per win total. A bar for each total, the taller the more seasons. The same
 * numbers are in a table behind the switch. Arrow keys read out one bar at a time, as the margin
 * chart does, so the bars are not only for a pointer.
 */
export function WinsChart({ bars, teamName, seasons }: WinsChartProps) {
  const [plotRef, width] = useWidth<HTMLDivElement>(DEFAULT_WIDTH);
  const [showTable, setShowTable] = useState(false);
  const [active, setActive] = useState<number | null>(null);
  const readoutId = useId();
  const most = Math.max(1, ...bars.map((bar) => bar.seasons));
  const slot = bars.length === 0 ? 0 : width / bars.length;
  const barWidth = Math.max(1, slot - 2);
  const activeBar = active === null ? null : (bars[active] ?? null);
  const summary = `${teamName}: simulated seasons by wins. ${basisLine(seasons)}`;
  const shown = bars.filter((bar) => bar.seasons > 0);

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
        <TableSwitch isSelected={showTable} onChange={setShowTable} />
      </figcaption>
      {showTable ? (
        <div className={styles.tableWrap}>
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
            aria-label={`${summary} Use the arrow keys to read out one total at a time.`}
            aria-describedby={readoutId}
            onKeyDown={onKeyDown}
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
            </svg>
          </div>
          <div className={styles.axis} aria-hidden="true">
            {bars.map((bar, index) =>
              bar.wins % LABEL_EVERY === 0 || index === bars.length - 1 ? (
                <span key={bar.wins} className={styles.tick} style={{ left: `${(index + 0.5) * slot}px` }}>
                  {count(bar.wins)}
                </span>
              ) : null,
            )}
          </div>
          <p id={readoutId} className={styles.readout} aria-live="polite">
            {activeBar === null ? "Use the arrow keys to read out one win total at a time." : barWords(activeBar)}
          </p>
        </>
      )}
    </figure>
  );
}
