"use client";

import { RangeTable, type RangeRow } from "@/components/ui/RangeTable";
import { TestNote } from "@/components/ui/TestNote";
import { percent, plain } from "@/components/ui/format";
import { STAT_ROWS, marksFor, rangeScale, statName } from "@/components/pages/eras/eraLogic";
import styles from "@/components/pages/eras/EraResult.module.css";
import type { EraStat, TestResult } from "@/lib/data/types";
import type { EraAnswer } from "@/lib/results/types";

export interface EraResultProps {
  readonly answer: EraAnswer;
  readonly tests: readonly TestResult[];
  /** The player's name and the two seasons, for the table caption. */
  readonly caption: string;
}

type Row = EraAnswer["rows"][number];

/** A percentage for the 3-point rate and a plain number for every count. */
function formatFor(stat: EraStat | "fg3_pct"): (x: number) => string {
  return stat === "fg3_pct" ? (x) => percent(x, 1) : (x) => plain(x, 1);
}

/** One table row: the stat in words with its marks, the recorded and the moved value, the range. */
function rowFor(row: Row, tests: readonly TestResult[]): RangeRow {
  const format = formatFor(row.stat);
  const marks = [
    ...marksFor(tests, row.stat),
    ...(row.aboveReal ? ["The top end is above every real season"] : []),
  ];
  const scale = rangeScale(row.stat, row.then, row.translated?.hi ?? null);
  return {
    key: row.stat,
    cells: {
      stat: (
        <>
          {statName(row.stat)}
          {marks.map((mark) => (
            <span key={mark} className={styles.mark}>
              {mark}
            </span>
          ))}
        </>
      ),
      then: row.then === null ? "not recorded" : format(row.then),
      moved: row.translated === null ? "no value" : format(row.translated.point),
    },
    range: row.translated,
    missingText: "no value",
    scale: {
      domain: scale.domain,
      format,
      ...(row.then === null ? {} : { reference: row.then }),
    },
  };
}

/** The era answer: the table in the order the page shows, then the two notes and the test note. */
export function EraResult({ answer, tests, caption }: EraResultProps) {
  const byStat = new Map(answer.rows.map((row) => [row.stat, row]));
  const rows = STAT_ROWS.flatMap((stat) => {
    const row = byStat.get(stat);
    return row === undefined ? [] : [rowFor(row, tests)];
  });
  return (
    <div className={styles.result}>
      <RangeTable
        caption={caption}
        columns={[
          { id: "stat", label: "Stat", rowHeader: true },
          { id: "then", label: "Then", numeric: true },
          { id: "moved", label: "Moved", numeric: true },
        ]}
        rows={rows}
        range={{ domain: [0, 1], format: (x) => plain(x, 1), label: "Range" }}
      />
      <div className={styles.notes}>
        <p>
          The dot is the same season in another league. The range is for a real later season, so
          it also holds age and a bad or good year. That is why it often reaches further down for a
          star.
        </p>
        <p>
          Each number is moved alone, so points need not match shots and free throws. The rate is
          per 36 minutes.
        </p>
      </div>
      <TestNote tiers={answer.tiers} />
    </div>
  );
}
