"use client";

import { type KeyboardEvent, useId, useRef } from "react";

import { useWidth } from "@/components/charts/useWidth";
import {
  type EraBand,
  type LabelInput,
  type PlacedLabel,
  nextTarget,
  placeEraLabels,
  placeLabels,
} from "@/components/pages/eras/eraLogic";
import styles from "@/components/pages/eras/SeasonStrip.module.css";
import sr from "@/components/ui/srOnly.module.css";

export interface SeasonStripProps {
  /** Every season of the index, oldest first. */
  readonly seasons: readonly string[];
  /** The league eras, as positions in `seasons`, with their years. */
  readonly bands: readonly EraBand[];
  /** Positions of the seasons the player played. */
  readonly played: readonly number[];
  /** Position of the season played, or null while none is chosen. */
  readonly from: number | null;
  /** Position of the season to move to, or null while none is chosen. */
  readonly to: number | null;
  readonly onTarget: (index: number) => void;
}

/** Pixels a label takes at 12px digits, with its padding. A layout estimate, not a model value. */
const CHAR_PX = 7;
const LABEL_PAD = 8;
/** Height of one row of labels, in pixels. */
const ROW_PX = 18;

function labelWidth(text: string): number {
  return text.length * CHAR_PX + LABEL_PAD;
}

/** Where a season's middle sits across the strip, as a share of its width. */
function share(index: number, count: number): number {
  return (index + 0.5) / count;
}

/** The labels of the chosen seasons, under the track. The list ends are not labelled, so no year is printed twice. */
function seasonLabels(
  seasons: readonly string[],
  from: number | null,
  to: number | null,
): LabelInput[] {
  const labels: LabelInput[] = [];
  for (const index of [from, to]) {
    const text = index === null ? undefined : seasons[index];
    if (index !== null && text !== undefined && !labels.some((l) => l.index === index)) {
      labels.push({ index, text, priority: 1 });
    }
  }
  return labels;
}

/** Plain words for the eras, so a screen reader hears the years the visible band shows. */
function erasDescription(bands: readonly EraBand[]): string {
  return `League eras: ${bands.map((band) => band.text).join("; ")}.`;
}

/**
 * The season strip: each league era as a quiet segment with its years, every season as a tick, the
 * seasons the player played marked, the season played as a ring and the target as a solid dot,
 * joined by a line. It is one tab stop: the arrow keys move the target, as in a list. The eras are
 * also read out in a description, so the years are not only on screen.
 */
export function SeasonStrip({ seasons, bands, played, from, to, onTarget }: SeasonStripProps) {
  const [measureRef, width] = useWidth<HTMLDivElement>(0);
  const optionRefs = useRef<(HTMLDivElement | null)[]>([]);
  const count = seasons.length;
  const stop = to ?? 0;
  const eraNote = useId();
  const center = (index: number): number => share(index, count) * width;

  const placed: PlacedLabel[] =
    width > 0 ? placeLabels(seasonLabels(seasons, from, to), center, width, labelWidth) : [];
  const bandPlaced: PlacedLabel[] = width > 0 ? placeEraLabels(bands, count, width, labelWidth) : [];

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>): void {
    const next = nextTarget(stop, event.key, count);
    if (next === null) return;
    event.preventDefault();
    onTarget(next);
    optionRefs.current[next]?.focus();
  }

  // The line joins the season played to the target, once both are chosen and differ.
  const ends =
    from !== null && to !== null && from !== to
      ? [share(from, count), share(to, count)].sort((a, b) => a - b)
      : null;

  return (
    <div className={styles.strip}>
      <div className={`${styles.layer} ${styles.above}`} aria-hidden="true">
        {bands.map((band, i) => (
          <span
            key={band.text}
            className={`${styles.era} ${i % 2 === 0 ? styles.eraA : styles.eraB}`}
            style={{
              left: `${(band.first / count) * 100}%`,
              width: `${((band.last - band.first + 1) / count) * 100}%`,
            }}
          />
        ))}
        {bandPlaced.map((label) => (
          <span key={label.text} className={styles.label} style={{ left: `${label.left}px` }}>
            {label.text}
          </span>
        ))}
      </div>
      <p id={eraNote} className={sr.srOnly}>
        {erasDescription(bands)}
      </p>
      <div
        ref={measureRef}
        role="listbox"
        aria-label="Season to move to"
        aria-describedby={eraNote}
        className={styles.track}
        onKeyDown={onKeyDown}
      >
        {ends === null ? null : (
          <span
            className={styles.line}
            aria-hidden="true"
            style={{
              left: `${(ends[0] ?? 0) * 100}%`,
              width: `${((ends[1] ?? 0) - (ends[0] ?? 0)) * 100}%`,
            }}
          />
        )}
        {seasons.map((season, index) => {
          const isFrom = index === from;
          const isTo = index === to;
          const isPlayed = played.includes(index);
          const named = [
            season,
            isPlayed ? "played" : "",
            isFrom ? "season played" : "",
            isTo ? "move to" : "",
          ]
            .filter((part) => part !== "")
            .join(", ");
          return (
            <div
              key={season}
              role="option"
              aria-selected={isTo}
              aria-label={named}
              tabIndex={index === stop ? 0 : -1}
              ref={(node) => {
                optionRefs.current[index] = node;
              }}
              className={styles.option}
              onClick={() => {
                onTarget(index);
                optionRefs.current[index]?.focus();
              }}
            >
              <span
                className={[
                  styles.tick,
                  isPlayed ? styles.played : "",
                  isFrom ? styles.from : "",
                  isTo ? styles.to : "",
                ]
                  .filter((part) => part !== "")
                  .join(" ")}
                aria-hidden="true"
              />
            </div>
          );
        })}
      </div>
      <div className={`${styles.layer} ${styles.below}`} aria-hidden="true">
        {placed.map((label) => (
          <span
            key={label.index}
            className={styles.label}
            style={{ left: `${label.left}px`, top: `${label.row * ROW_PX}px` }}
          >
            {label.text}
          </span>
        ))}
      </div>
    </div>
  );
}
