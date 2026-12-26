"use client";

import { useId, useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";

import { count, signed } from "@/components/ui/format";
import { useWidth } from "@/components/charts/useWidth";
import { TableSwitch } from "@/components/charts/TableSwitch";
import { linearScale, niceDomain, niceTicks } from "@/components/charts/scale";
import { insideRange, isInside, PLOT_INSET, stackDots } from "@/components/charts/stack";
import type { FieldPoint } from "@/lib/data/types";
import type { Estimate } from "@/lib/results/types";

import styles from "./TeamField.module.css";

const HEIGHT = 240;
const DOT_RADIUS = 3.5;
const DOT_GAP = 2;
const DEFAULT_WIDTH = 640;
/** How close, in pixels, a pointer must be to a dot to read it out. */
const HOVER_REACH = 12;

export interface TeamFieldProps {
  /** Every real team season, one dot each. */
  readonly seasons: readonly FieldPoint[];
  /** This team's net rating, with its likely range. */
  readonly estimate: Estimate;
}

/**
 * Every real team season as a dot on a net rating axis. Dots inside the team's range are green,
 * the rest grey, and a line marks the estimate. Pointing, tapping and the arrow keys read one dot
 * out; a tap keeps its read-out after the finger lifts. With no room for the dots it says so and
 * points to the table, and the summary stays.
 */
export function TeamField({ seasons, estimate }: TeamFieldProps) {
  const [plotRef, width] = useWidth<HTMLDivElement>(DEFAULT_WIDTH);
  const [showTable, setShowTable] = useState(false);
  const [rank, setRank] = useState<number | null>(null);
  const readoutId = useId();
  const values = useMemo(() => seasons.map((season) => season.net), [seasons]);
  const domain = useMemo(
    () => niceDomain([...values, estimate.lo, estimate.hi]),
    [values, estimate.lo, estimate.hi],
  );
  const scale = linearScale(domain, [PLOT_INSET, width - PLOT_INSET]);
  const layout = useMemo(
    () => stackDots(values, domain, { width, height: HEIGHT, radius: DOT_RADIUS, gap: DOT_GAP }),
    [values, domain, width],
  );
  // Seasons from the lowest net rating to the highest: the arrow keys walk this order.
  const order = useMemo(
    () => seasons.map((_, index) => index).sort((a, b) => (values[a] ?? 0) - (values[b] ?? 0)),
    [seasons, values],
  );
  const ticks = niceTicks(domain, 6);
  const inside = insideRange(values, estimate);
  const activeIndex = rank === null ? null : (order[rank] ?? null);
  const active = activeIndex === null ? null : (seasons[activeIndex] ?? null);

  /** The rank of the season whose net rating is nearest the target. */
  const nearestRank = (target: number): number => {
    let best = 0;
    for (let r = 1; r < order.length; r += 1) {
      const current = values[order[r] ?? 0] ?? 0;
      const previous = values[order[best] ?? 0] ?? 0;
      if (Math.abs(current - target) < Math.abs(previous - target)) best = r;
    }
    return best;
  };

  const readAt = (event: PointerEvent<HTMLDivElement>): void => {
    if (layout === null) return;
    const box = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let nearest = -1;
    let nearestDistance = Number.POSITIVE_INFINITY;
    for (const dot of layout.dots) {
      const distance = Math.hypot(dot.x - px, dot.y - py);
      if (distance < nearestDistance) {
        nearest = dot.index;
        nearestDistance = distance;
      }
    }
    if (nearestDistance <= HOVER_REACH) {
      setRank(order.indexOf(nearest));
    } else if (event.pointerType === "mouse") {
      // A mouse that has left the dots has nothing to read. A finger keeps the last read-out.
      setRank(null);
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === "Escape") {
      setRank(null);
      return;
    }
    const last = order.length - 1;
    const moves: Record<string, number> = {
      ArrowRight: Math.min(last, (rank ?? 0) + 1),
      ArrowUp: Math.min(last, (rank ?? 0) + 1),
      ArrowLeft: Math.max(0, (rank ?? 0) - 1),
      ArrowDown: Math.max(0, (rank ?? 0) - 1),
      Home: 0,
      End: last,
    };
    const target = moves[event.key];
    if (target === undefined) return;
    event.preventDefault();
    // The first press reads the dot nearest the estimate; the next presses walk from there.
    setRank(rank === null ? nearestRank(estimate.point) : target);
  };

  const summary =
    `${count(seasons.length)} real team seasons by net rating. This team is likely between ` +
    `${signed(estimate.lo)} and ${signed(estimate.hi)}, at ${signed(estimate.point)}. ` +
    `${count(inside)} of ${count(seasons.length)} seasons fall inside that range.`;

  return (
    <figure className={styles.figure}>
      <figcaption className={styles.caption}>
        <p>{summary}</p>
        <TableSwitch isSelected={showTable} onChange={setShowTable} />
      </figcaption>
      {showTable ? (
        <div className={styles.tableWrap} role="region" tabIndex={0} aria-label="Team seasons by net rating">
          <table className={styles.table}>
            <caption className={styles.tableCaption}>Team seasons by net rating</caption>
            <thead>
              <tr>
                <th scope="col">Season</th>
                <th scope="col">Team</th>
                <th scope="col" className={styles.num}>
                  Net rating
                </th>
              </tr>
            </thead>
            <tbody>
              {seasons.map((season) => (
                <tr key={`${season.season}-${season.teamId}`}>
                  <th scope="row">{season.season}</th>
                  <td>{season.name}</td>
                  <td className={styles.num}>{signed(season.net)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        // Measured on the outside, so the chart comes back when its box grows again.
        <div ref={plotRef} className={styles.chart}>
          {layout === null ? (
            <p>The dots do not fit here, so switch on Show as table to see every season.</p>
          ) : (
            <>
              <div
                className={styles.plot}
                role="group"
                tabIndex={0}
                aria-label="Team seasons by net rating. Use the arrow keys to read out one dot at a time."
                aria-describedby={readoutId}
                onPointerDown={readAt}
                onPointerMove={(event) => {
                  if (event.pointerType === "mouse") readAt(event);
                }}
                onPointerLeave={(event) => {
                  if (event.pointerType === "mouse") setRank(null);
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
                  <rect
                    data-role="band"
                    className={styles.band}
                    x={scale(estimate.lo)}
                    y={0}
                    width={Math.max(0, scale(estimate.hi) - scale(estimate.lo))}
                    height={HEIGHT}
                  />
                  <line
                    data-role="estimate"
                    className={styles.estimate}
                    x1={scale(estimate.point)}
                    x2={scale(estimate.point)}
                    y1={0}
                    y2={HEIGHT}
                  />
                  {layout.dots.map((dot) => {
                    const value = values[dot.index] ?? 0;
                    return (
                      <circle
                        key={dot.index}
                        data-inside={isInside(value, estimate) ? "yes" : "no"}
                        className={isInside(value, estimate) ? styles.dotIn : styles.dotOut}
                        cx={dot.x}
                        cy={dot.y}
                        r={layout.radius}
                      />
                    );
                  })}
                  {activeIndex === null ? null : (
                    <circle
                      data-role="active"
                      className={styles.active}
                      cx={layout.dots[activeIndex]?.x ?? 0}
                      cy={layout.dots[activeIndex]?.y ?? 0}
                      r={layout.radius + 3}
                    />
                  )}
                </svg>
              </div>
              <div className={styles.axis} aria-hidden="true">
                {ticks.map((tick) => (
                  <span
                    key={tick}
                    className={styles.tick}
                    style={{ left: `${(scale(tick) / width) * 100}%` }}
                  >
                    {signed(tick, 0)}
                  </span>
                ))}
              </div>
              <p className={styles.key}>
                Each dot is one real team season, {count(seasons.length)} in all. Green dots fall inside
                this team&apos;s range. The line marks the estimate. Net rating is points per 100
                possessions.
              </p>
              <p id={readoutId} className={styles.readout} aria-live="polite">
                {active === null
                  ? "Point at a dot, tap it, or use the arrow keys."
                  : `${active.name}, ${active.season}: ${signed(active.net)}`}
              </p>
            </>
          )}
        </div>
      )}
    </figure>
  );
}
