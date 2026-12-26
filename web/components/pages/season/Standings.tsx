import sr from "@/components/ui/srOnly.module.css";
import type { Conference } from "@/lib/data/types";
import type { StandingRow } from "@/components/pages/season/seasonTable";

import styles from "./Standings.module.css";

const CONFERENCES: readonly Conference[] = ["East", "West"];
/** A season written as 2025-26, which may wrap at its hyphen unless it is kept whole. */
const SEASON_WORD = /(\d{4}-\d{2})/;
/** How each conference is named in a sentence: "Eastern conference standings". */
const ADJECTIVE: Record<Conference, string> = { East: "Eastern", West: "Western" };

/** A team's name with each season kept on one line, so "2025-26" never splits across two. */
function NameWords({ name }: { readonly name: string }) {
  return (
    <>
      {name.split(SEASON_WORD).map((part, index) =>
        index % 2 === 1 ? (
          <span key={index} className={styles.season}>
            {part}
          </span>
        ) : (
          part
        ),
      )}
    </>
  );
}

export interface StandingsProps {
  readonly tables: Record<Conference, readonly StandingRow[]>;
}

/**
 * The two conference tables: each team's mean wins, its range and its real record. The built team
 * is marked in words in its own row, so the mark does not depend on colour.
 */
export function Standings({ tables }: StandingsProps) {
  return (
    <div className={styles.frame}>
      <div className={styles.tables}>
        {CONFERENCES.map((conf) => (
          <section key={conf} className={styles.conference} aria-label={`${ADJECTIVE[conf]} conference standings`}>
            <h3 className={styles.heading}>{conf}</h3>
            <table className={styles.table}>
              <caption className={sr.srOnly}>{`${conf} standings: average wins, range and real record`}</caption>
              <thead>
                <tr>
                  <th scope="col">Team</th>
                  <th scope="col" className={styles.num}>
                    Average wins
                  </th>
                  <th scope="col" className={styles.num}>
                    Range
                  </th>
                  <th scope="col" className={styles.num}>
                    Real record
                  </th>
                </tr>
              </thead>
              <tbody>
                {tables[conf].map((row) => (
                  <tr key={row.key} data-built={row.built ? "yes" : undefined} className={row.built ? styles.built : undefined}>
                    <th scope="row" className={styles.name}>
                      <span>
                        <NameWords name={row.name} />
                      </span>
                      {row.tag === "" ? null : <span className={styles.tag}>{row.tag}</span>}
                    </th>
                    <td className={styles.num}>{row.average}</td>
                    <td className={styles.num}>{row.range}</td>
                    <td className={styles.num}>{row.record}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        ))}
      </div>
    </div>
  );
}
