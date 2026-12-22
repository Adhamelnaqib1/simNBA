"use client";

import { useId, useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";

import { signed, span } from "@/components/ui/format";
import { useWidth } from "@/components/charts/useWidth";
import { TableSwitch } from "@/components/charts/TableSwitch";
import { linearScale, niceDomain, niceTicks } from "@/components/charts/scale";
import { insideRange, isInside, stackDots } from "@/components/charts/stack";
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
  readonly value: "net";
}

/**
 * Every real team season as a dot on a net rating axis. Dots inside the team's range are green,
 * the rest grey, and a line marks the estimate. Hover, touch and the arrow keys read one dot out.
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
  const dots = useMemo(
    () => stackDots(values, domain, { width, height: HEIGHT, radius: DOT_RADIUS, gap: DOT_GAP }),
    [values, domain, width],
  );
  // Seasons from the lowest net rating to the highest: the arrow keys walk this order.
  const order = useMemo(
    () => seasons.map((_, index) => index).sort((a, b) => (values[a] ?? 0) - (values[b] ?? 0)),
    [seasons, values],
  );
  const x = linearScale(domain, [0, width]);
  const ticks = niceTicks(domain, 6);
  const inside = insideRange(values, estimate);
  const activeIndex = rank === null ? null : (order[rank] ?? null);
  const active = activeIndex === null ? null : (seasons[activeIndex] ?? null);

  const nearestRank = (target: number): number => {
    let best = 0;
    for (let r = 1; r < order.length; r += 1) {
      const current = values[order[r] ?? 0] ?? 0;
      const previous = values[order[best] ?? 0] ?? 0;
      if (Math.abs(current - target) < Math.abs(previous - target)) best = r;
    }
    return best;
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    const box = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let nearest = -1;
    let nearestDistance = Number.POSITIVE_INFINITY;
    for (const dot of dots) {
      const distance = Math.hypot(dot.x - px, dot.y - py);
      if (distance < nearestDistance) {
        nearest = dot.index;
        nearestDistance = distance;
      }
    }
    setRank(nearestDistance <= HOVER_REACH ? order.indexOf(nearest) : null);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === "Escape") {
      setRank(null);
      return;
    }
    const last = order.length - 1;
    const current = rank ?? nearestRank(estimate.point);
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
    setRank(target);
  };

  const summary =
    `${seasons.length} real team seasons by net rating. This team is likely between ` +
    `${span(estimate.lo, estimate.hi, signed)}, at ${signed(estimate.point)}. ` +
    `${inside} of ${seasons.length} seasons fall inside that range.`;

  return (
    <figure className={styles.figure}>
      <figcaption className={styles.caption}>
        <p>{summary}</p>
        <TableSwitch isSelected={showTable} onChange={setShowTable} />
      </figcaption>
      {showTable ? (
        <div className={styles.tableWrap}>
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
        <>
          <div
            ref={plotRef}
            className={styles.plot}
            role="group"
            tabIndex={0}
            aria-label="Team seasons by net rating. Use the arrow keys to read out one dot at a time."
            aria-describedby={readoutId}
            onPointerMove={onPointerMove}
            onPointerLeave={() => setRank(null)}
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
                className={styles.band}
                x={x(estimate.lo)}
                y={0}
                width={Math.max(0, x(estimate.hi) - x(estimate.lo))}
                height={HEIGHT}
              />
              <line
                className={styles.estimate}
                x1={x(estimate.point)}
                x2={x(estimate.point)}
                y1={0}
                y2={HEIGHT}
              />
              {dots.map((dot) => (
                <circle
                  key={dot.index}
                  className={isInside(values[dot.index] ?? 0, estimate) ? styles.dotIn : styles.dotOut}
                  cx={dot.x}
                  cy={dot.y}
                  r={DOT_RADIUS}
                />
              ))}
              {activeIndex === null ? null : (
                <circle
                  className={styles.active}
                  cx={dots[activeIndex]?.x ?? 0}
                  cy={dots[activeIndex]?.y ?? 0}
                  r={DOT_RADIUS + 3}
                />
              )}
            </svg>
          </div>
          <div className={styles.axis} aria-hidden="true">
            {ticks.map((tick) => (
              <span
                key={tick}
                className={styles.tick}
                style={{ left: `${(x(tick) / width) * 100}%` }}
              >
                {signed(tick, 0)}
              </span>
            ))}
          </div>
          <p className={styles.key}>
            Each dot is one real team season, {seasons.length} in all. Green dots fall inside this
            team&apos;s range. The line marks the estimate. Net rating is points per 100 possessions.
          </p>
          <p id={readoutId} className={styles.readout} aria-live="polite">
            {active === null
              ? "Move over a dot or use the arrow keys to read it out."
              : `${active.name}, ${active.season}: ${signed(active.net)}`}
          </p>
        </>
      )}
    </figure>
  );
}
