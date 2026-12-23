import type { ReactNode } from "react";

import { mayBreakInside, staysWhole } from "@/components/ui/cellWords";
import { RangeMark } from "@/components/ui/RangeMark";
import type { Estimate } from "@/lib/results/types";

import styles from "./RangeTable.module.css";

export interface RangeColumn {
  /** Unique key; the row's cells are given by it. */
  readonly id: string;
  readonly label: string;
  /** Numbers are set to the right and in tabular figures. */
  readonly numeric?: boolean;
  /** Exactly one column is the row header: the name of each row. */
  readonly rowHeader?: boolean;
}

export interface RangeScale {
  readonly domain: readonly [number, number];
  readonly format: (x: number) => string;
  readonly reference?: number;
}

export interface RangeRow {
  readonly key: string;
  /** One cell per column id. */
  readonly cells: Readonly<Record<string, ReactNode>>;
  /** The row's likely range; null or absent shows the missing text. */
  readonly range?: Estimate | null;
  /** A row may bring its own scale instead of the table's. */
  readonly scale?: RangeScale;
  /** Said in place of the mark when the row has no range, for example "not recorded". */
  readonly missingText?: string;
}

export interface RangeTableProps {
  readonly caption: string;
  /** The columns in the order they show. The range column, if any, comes last. */
  readonly columns: readonly RangeColumn[];
  readonly rows: readonly RangeRow[];
  /** Adds a last column of range marks on one scale unless a row brings its own. */
  readonly range?: RangeScale & { readonly label: string };
}

/** The classes of a plain cell; none at all when no class applies, so the markup has no empty class. */
function plainCellClass(cell: ReactNode, numeric: boolean): string | undefined {
  const classes = [numeric ? styles.num : "", staysWhole(cell, numeric) ? styles.whole : ""];
  return classes.filter(Boolean).join(" ") || undefined;
}

/** A real table: one row header, tabular figures and an optional column of range marks. */
export function RangeTable({ caption, columns, rows, range }: RangeTableProps) {
  const headers = columns.filter((column) => column.rowHeader === true);
  if (headers.length !== 1) {
    throw new RangeError("A range table needs exactly one column marked rowHeader");
  }
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className={styles.caption}>{caption}</caption>
        <thead>
          <tr>
            {columns.map((column) => (
              <th
                key={column.id}
                scope="col"
                className={column.numeric === true ? styles.num : undefined}
              >
                {column.label}
              </th>
            ))}
            {range === undefined ? null : <th scope="col">{range.label}</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key}>
              {columns.map((column) =>
                column.rowHeader === true ? (
                  <th
                    key={column.id}
                    scope="row"
                    className={mayBreakInside(row.cells[column.id]) ? styles.long : undefined}
                  >
                    {row.cells[column.id]}
                  </th>
                ) : (
                  <td
                    key={column.id}
                    className={plainCellClass(row.cells[column.id], column.numeric === true)}
                  >
                    {row.cells[column.id]}
                  </td>
                ),
              )}
              {range === undefined ? null : (
                <td className={styles.rangeCell}>
                  <RangeMark
                    estimate={row.range ?? null}
                    domain={(row.scale ?? range).domain}
                    format={(row.scale ?? range).format}
                    reference={(row.scale ?? range).reference}
                    missingText={row.missingText}
                    compact
                    fill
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
