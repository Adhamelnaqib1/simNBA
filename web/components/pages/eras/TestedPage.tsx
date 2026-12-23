"use client";

import type { ReactNode } from "react";

import { WithData } from "@/components/pages/frame";
import {
  coverageWords,
  countSentence,
  groupByTool,
  shrinkErrorSentence,
  shrinkSimulatorSentence,
  tallies,
  verdictWord,
} from "@/components/pages/eras/testedLogic";
import { STAT_ROWS, statName } from "@/components/pages/eras/eraLogic";
import { percent, plain } from "@/components/ui/format";
import { tierWords } from "@/components/ui/words";
import type { Coverage, Meta, TestResult, ToolPage } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";

import styles from "@/components/pages/eras/TestedPage.module.css";

const TOOL_NAMES: Record<ToolPage, string> = {
  team: "Team builder",
  swap: "Player swap",
  fit: "System fit",
  eras: "Era machine",
  simulator: "Simulator",
  trade: "Trade lab",
};

/** Words for each measure of the range check. The numbers come from the file. */
const COVERAGE_WORDS: Record<keyof Meta["coverage"], string> = {
  net: "Team net rating",
  ortg: "Offence",
  drtg: "Defence",
  margin: "Final margin",
  change: "Change in net when players move",
  changeWithSeason: "Change in net with a season's drift",
  netBefore: "Before we widened the ranges",
};

const COVERAGE_ORDER: (keyof Meta["coverage"])[] = [
  "net",
  "ortg",
  "drtg",
  "margin",
  "change",
  "changeWithSeason",
  "netBefore",
];

/** A table cell that says which column it is under, for the stacked layout on a phone. */
function Cell({ label, children }: { readonly label: string; readonly children: ReactNode }) {
  return <td data-label={label}>{children}</td>;
}

/** One tool's comparisons: one row per comparison, the words of the verdict beside the scores. */
function ResultTable({ tests }: { readonly tests: readonly TestResult[] }) {
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className={styles.caption}>Comparisons for this tool</caption>
        <thead>
          <tr>
            <th scope="col">What was tested</th>
            <th scope="col">Against</th>
            <th scope="col" className={styles.num}>Model</th>
            <th scope="col" className={styles.num}>Baseline</th>
            <th scope="col">Result</th>
            <th scope="col" className={styles.num}>Cases</th>
          </tr>
        </thead>
        <tbody>
          {tests.map((test) => (
            <tr key={test.key}>
              <Cell label="What was tested">
                <span className={styles.strong}>{test.target}</span>
                <span className={styles.small}>
                  {test.metric}, {test.heldout}
                </span>
              </Cell>
              <Cell label="Against">{test.baseline}</Cell>
              <Cell label="Model">
                <span className={styles.num}>{plain(test.modelScore, 3)}</span>
              </Cell>
              <Cell label="Baseline">
                <span className={styles.num}>{plain(test.baselineScore, 3)}</span>
              </Cell>
              <Cell label="Result">{verdictWord(test.verdict)}</Cell>
              <Cell label="Cases">
                <span className={styles.num}>{plain(test.n, 0)}</span>
              </Cell>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The Era machine's comparisons: one row per stat and one column per baseline, in words. */
function EraGrid({ tests }: { readonly tests: readonly TestResult[] }) {
  const baselines = [...new Set(tests.map((t) => t.baseline))];
  const stats = STAT_ROWS.filter((stat) => tests.some((t) => t.stat === stat));
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className={styles.caption}>Era machine, one row per stat</caption>
        <thead>
          <tr>
            <th scope="col">Stat</th>
            {baselines.map((baseline) => (
              <th key={baseline} scope="col">
                {baseline}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {stats.map((stat) => (
            <tr key={stat}>
              <th scope="row">{statName(stat)}</th>
              {baselines.map((baseline) => {
                const test = tests.find((t) => t.stat === stat && t.baseline === baseline);
                return (
                  <Cell key={baseline} label={baseline}>
                    {test === undefined ? (
                      "not tested"
                    ) : (
                      <>
                        {verdictWord(test.verdict)}
                        <span className={styles.small}>
                          {plain(test.modelScore, 2)} against {plain(test.baselineScore, 2)}
                        </span>
                      </>
                    )}
                  </Cell>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function CoverageTable({ coverage }: { readonly coverage: Meta["coverage"] }) {
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className={styles.caption}>Held out of the tests</caption>
        <thead>
          <tr>
            <th scope="col">Measure</th>
            <th scope="col" className={styles.num}>Held</th>
            <th scope="col" className={styles.num}>Share</th>
            <th scope="col" className={styles.num}>Should be</th>
          </tr>
        </thead>
        <tbody>
          {COVERAGE_ORDER.map((key) => {
            const item: Coverage = coverage[key];
            return (
              <tr key={key}>
                <th scope="row">{COVERAGE_WORDS[key]}</th>
                <Cell label="Held">
                  <span className={styles.num}>
                    {item.held} of {item.n}
                  </span>
                </Cell>
                <Cell label="Share">
                  <span className={styles.num}>{percent(item.coverage, 0)}</span>
                  <span className={styles.small}>{coverageWords(item.coverage, item.nominal)}</span>
                </Cell>
                <Cell label="Should be">
                  <span className={styles.num}>{percent(item.nominal, 0)}</span>
                </Cell>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** The testing page: how far to trust the site, in plain words, with the numbers from the file. */
function TestedBody({ meta }: { readonly meta: Meta }) {
  const counts = tallies(meta.tests);
  const groups = groupByTool(meta.tests);
  const below = Object.values(meta.coverage).some((c) => c.coverage < c.nominal);
  const simulatorShrink = meta.tests.find((t) => t.key === "simulator-shrink");
  const { shrink } = meta;
  return (
    <article className={styles.page}>
      <h1>How it was tested</h1>
      <p className={styles.lead}>
        Every tool was tested on seasons or players it had not learned from. Here is where it did
        well, where it tied and where it lost.
      </p>

      <section id="results" aria-labelledby="results-title">
        <h2 id="results-title">Wins, ties and losses</h2>
        <p>{countSentence(counts)}</p>
        <p>With {meta.tests.length} comparisons a few can come out well or badly by luck.</p>
        {groups.map((group) => (
          <section key={group.tool} aria-label={TOOL_NAMES[group.tool]} className={styles.group}>
            <h3>{TOOL_NAMES[group.tool]}</h3>
            {group.tool === "eras" ? (
              <EraGrid tests={group.tests} />
            ) : (
              <ResultTable tests={group.tests} />
            )}
          </section>
        ))}
      </section>

      <section id="coverage" aria-labelledby="coverage-title">
        <h2 id="coverage-title">How often the likely range was right</h2>
        <CoverageTable coverage={meta.coverage} />
      </section>

      <section id="likely" aria-labelledby="likely-title">
        <h2 id="likely-title">What likely means</h2>
        <p>
          Likely between A and B means the middle 95% of what the model thinks can happen.
          {below
            ? " In the tests real teams landed inside it less often than that, as the table shows."
            : ""}
        </p>
      </section>

      <section id="pulled" aria-labelledby="pulled-title">
        <h2 id="pulled-title">Pulled toward the average</h2>
        <p>
          The ratings are pulled toward the league average by a factor of {plain(shrink.factor, 2)},
          within {plain(shrink.lo, 2)} to {plain(shrink.hi, 2)}. It was learned on {shrink.n} team
          seasons.
        </p>
        <p>
          {shrinkErrorSentence({ before: shrink.heldout.before, after: shrink.heldout.after })}
        </p>
        {shrinkSimulatorSentence(simulatorShrink) === null ? null : (
          <p>{shrinkSimulatorSentence(simulatorShrink)}</p>
        )}
      </section>

      <section id="made-of" aria-labelledby="made-of-title">
        <h2 id="made-of-title">What the ratings are made of</h2>
        <p>
          The ratings use seasons from {meta.ratings.trainSeasons[0]} to{" "}
          {meta.ratings.trainSeasons[1]}, {meta.ratings.draws} draws, and the seed{" "}
          {meta.ratings.seed}. Built from {tierWords(meta.provenance.projection.tiers)}.
        </p>
        <p>
          {meta.ratings.includesHeldout
            ? `The app's ratings also use the two test seasons. The tests used ratings that stop at ${meta.ratings.testedThrough}.`
            : "The app's ratings do not use the two test seasons."}
        </p>
      </section>

      <section id="tested-before" aria-labelledby="tested-before-title">
        <h2 id="tested-before-title">Tested before</h2>
        <p>
          The Era machine&apos;s test players had been scored once before, for an earlier method. The
          wider ranges and the pull toward the average were added after we saw the first test come
          out too narrow.
        </p>
      </section>

      <section id="unknown" aria-labelledby="unknown-title">
        <h2 id="unknown-title">What this does not know</h2>
        <ul className={styles.list}>
          <li>
            Age. One rating per player covers all seasons since the first training season.
          </li>
          <li>Injuries.</li>
          <li>Salaries.</li>
          <li>Coaching.</li>
          <li>How players fit together.</li>
        </ul>
      </section>
    </article>
  );
}

async function loadMetaFile(source: PageSource): Promise<Meta> {
  return source.data.loadMeta();
}

/** The testing page. It reads only meta.json, so it has no engine and no address to keep. */
export function TestedPage({ source }: { readonly source: PageSource }) {
  return (
    <WithData load={() => loadMetaFile(source)} loadKey="tested" minHeight={480}>
      {(meta) => <TestedBody meta={meta} />}
    </WithData>
  );
}
