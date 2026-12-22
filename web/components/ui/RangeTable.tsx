import type { ReactNode } from "react";

import { RangeMark } from "@/components/ui/RangeMark";
import type { Estimate } from "@/lib/results/types";

import styles from "./RangeTable.module.css";

export interface RangeColumn {
  readonly label: string;
  /** Numbers are set to the right and in tabular figures. */
  readonly numeric?: boolean;
}

export interface RangeRow {
  readonly key: string;
  readonly header: string;
  readonly cells: readonly ReactNode[];
  /** The row's likely range, when the table has a range column. */
  readonly range?: Estimate | null;
}

export interface RangeTableProps {
  readonly caption: string;
  readonly columns: readonly RangeColumn[];
  readonly rows: readonly RangeRow[];
  /** Adds a last column of range marks on one shared scale. */
  readonly range?: {
    readonly label: string;
    readonly domain: readonly [number, number];
    readonly format: (x: number) => string;
    readonly reference?: number;
  };
}

/** A real table: row headers, tabular figures and an optional column of range marks. */
export function RangeTable({ caption, columns, rows, range }: RangeTableProps) {
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className={styles.caption}>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Name</th>
            {columns.map((column) => (
              <th key={column.label} scope="col" className={column.numeric ? styles.num : undefined}>
                {column.label}
              </th>
            ))}
            {range === undefined ? null : (
              <th scope="col" className={styles.rangeHead}>
                {range.label}
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key}>
              <th scope="row">{row.header}</th>
              {row.cells.map((cell, index) => (
                <td
                  key={`${row.key}-${columns[index]?.label ?? index}`}
                  className={columns[index]?.numeric ? styles.num : undefined}
                >
                  {cell}
                </td>
              ))}
              {range === undefined ? null : (
                <td className={styles.rangeCell}>
                  <RangeMark
                    estimate={row.range ?? null}
                    domain={range.domain}
                    format={range.format}
                    reference={range.reference}
                    compact
                  />
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
