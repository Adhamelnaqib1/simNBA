"use client";

import { type ReactNode, useEffect, useRef } from "react";

import { WithData } from "@/components/pages/frame";
import { STAT_ROWS, statName } from "@/components/pages/eras/eraLogic";
import {
  coverageWords,
  countSentence,
  gridCaption,
  groupByTool,
  learnedPullSentence,
  lineupSentence,
  scorePair,
  seasonRangeSentence,
  seasonTestRow,
  seasonZSentence,
  shrinkErrorSentence,
  shrinkSimulatorSentence,
  splitEraTests,
  tallies,
  type ToolGroup,
  groupTitle,
  usageMissingSentence,
  verdictWord,
} from "@/components/pages/eras/testedLogic";
import { count, percent } from "@/components/ui/format";
import sr from "@/components/ui/srOnly.module.css";
import { tierWords } from "@/components/ui/words";
import type { Coverage, Meta, SeasonIndex, SimFile, TestResult } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";

import styles from "@/components/pages/eras/TestedPage.module.css";

/** Words for each measure of the range check. The numbers come from the file. */
const COVERAGE_WORDS: Record<keyof Meta["coverage"], string> = {
  net: "Team net rating",
  ortg: "Offence, compared with the season's average",
  drtg: "Defence, compared with the season's average",
  margin: "Final margin",
  change: "Change in net between seasons, whole teams",
  changeWithSeason: "Change in net with a season's drift",
  netBefore: "Team net rating without the error allowance and the pull toward the average",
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

/** A cell. A numeric cell is set to the right, so its figures and its header share one edge. */
function Cell({
  label,
  numeric = false,
  children,
}: {
  readonly label: string;
  readonly numeric?: boolean;
  readonly children: ReactNode;
}) {
  return (
    <td data-label={label} className={numeric ? styles.num : undefined}>
      {children}
    </td>
  );
}

/** One group's comparisons: one row per comparison, its name in the row header, the verdict in words. */
function ResultTable({ tests, name }: { readonly tests: readonly TestResult[]; readonly name: string }) {
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className={sr.srOnly}>Comparisons for {name}</caption>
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
              <th scope="row">
                <span className={styles.strong}>{test.target}</span>
                <span className={styles.small}>
                  {test.metric}, {test.heldout}
                </span>
              </th>
              <Cell label="Against">{test.baseline}</Cell>
              <Cell label="Model" numeric>
                {scorePair(test.modelScore, test.baselineScore)[0]}
              </Cell>
              <Cell label="Baseline" numeric>
                {scorePair(test.modelScore, test.baselineScore)[1]}
              </Cell>
              <Cell label="Result">{verdictWord(test.verdict)}</Cell>
              <Cell label="Cases" numeric>
                {count(test.n)}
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
        <caption className={sr.srOnly}>Era machine comparisons, one row per stat</caption>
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
                          {scorePair(test.modelScore, test.baselineScore).join(" against ")}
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
        <caption className={styles.caption}>Test seasons the model had not seen</caption>
        <thead>
          <tr>
            <th scope="col">Measure</th>
            <th scope="col" className={styles.num}>Held</th>
            <th scope="col" className={styles.num}>Share</th>
            <th scope="col" className={styles.num}>Should be</th>
            <th scope="col">Result</th>
          </tr>
        </thead>
        <tbody>
          {COVERAGE_ORDER.map((key) => {
            const item: Coverage = coverage[key];
            return (
              <tr key={key}>
                <th scope="row">{COVERAGE_WORDS[key]}</th>
                <Cell label="Held" numeric>
                  {count(item.held)} of {count(item.n)}
                </Cell>
                <Cell label="Share" numeric>
                  {percent(item.coverage, 0)}
                </Cell>
                <Cell label="Should be" numeric>
                  {percent(item.nominal, 0)}
                </Cell>
                <Cell label="Result">{coverageWords(item.coverage, item.nominal)}</Cell>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/**
 * One group of results: the Era machine's grid and its leftovers, or a plain table. Notes, when
 * given, sit directly under the group's table, in order.
 */
function TestGroup({
  group,
  notes,
}: {
  readonly group: ToolGroup;
  readonly notes?: readonly string[];
}) {
  const name = groupTitle(group);
  if (group.tool !== "eras") {
    return (
      <section aria-label={name} className={styles.group}>
        <h3>{name}</h3>
        <ResultTable tests={group.tests} name={name} />
        {notes?.map((text) => <p key={text}>{text}</p>)}
      </section>
    );
  }
  const { cells, rest } = splitEraTests(group.tests);
  return (
    <section aria-label={name} className={styles.group}>
      <h3>{name}</h3>
      {cells.length > 0 ? (
        <>
          <p className={styles.small}>{gridCaption(cells)}</p>
          <EraGrid tests={cells} />
        </>
      ) : null}
      {rest.length > 0 ? <ResultTable tests={rest} name={`${name}, other comparisons`} /> : null}
    </section>
  );
}

/** The section ids the page draws. An address hash scrolls only when it is one of these. */
const SECTION_IDS: readonly string[] = [
  "results",
  "season-simulator",
  "coverage",
  "likely",
  "pulled",
  "made-of",
  "tested-before",
  "unknown",
];

/**
 * Scrolls to the section the address names, once, after the sections are drawn. The page draws
 * after its files load, so the browser's own jump to the hash finds nothing. It does nothing when
 * the visitor has already scrolled or the hash is not a section.
 */
function OpenAtHash(): null {
  // Strict mode runs mount effects twice in development; the ref keeps this to one scroll.
  const done = useRef(false);
  useEffect(() => {
    if (done.current) return;
    done.current = true;
    const id = window.location.hash.slice(1);
    if (!SECTION_IDS.includes(id) || window.scrollY > 0) return;
    const panel = document.getElementById(id);
    if (panel === null) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    panel.scrollIntoView({ block: "start", behavior: reduced ? "auto" : "smooth" });
  }, []);
  return null;
}

/** The testing page: how far to trust the site, in plain words, with the numbers from the file. */
export function TestedBody({
  meta,
  lineup,
  seasonTest,
}: {
  readonly meta: Meta;
  readonly lineup: string;
  /** The season simulator's test, from seasons/index.json. */
  readonly seasonTest: SeasonIndex["test"];
}) {
  // The season simulator's row is shown in the results, so it counts with the others.
  const seasonRow = seasonTestRow(seasonTest);
  const shownTests = [...meta.tests, seasonRow];
  const counts = tallies(shownTests);
  const groups: ToolGroup[] = groupByTool(meta.tests);
  // The range sentence looks at the net rating alone: the other measures would always trigger it.
  const netBelow = meta.coverage.net.coverage < meta.coverage.net.nominal;
  const simulatorSentence = shrinkSimulatorSentence(
    meta.tests.find((t) => t.key === "simulator-shrink"),
  );
  const usageSentence = usageMissingSentence(meta.simulatorUsageMissing);
  const hasSimulator = groups.some((group) => group.tool === "simulator");
  const pullVerdict = meta.tests.find((t) => t.key === "shrink-heldout")?.verdict ?? null;
  const { shrink, ratings } = meta;
  return (
    <article className={styles.page}>
      <OpenAtHash />
      <h1>How it was tested</h1>
      <p className={styles.lead}>
        Most tools were tested on seasons or players they had not learned from; each row says which.
        Here is where they did well, where they tied and where they lost.
      </p>

      <section id="results" aria-labelledby="results-title">
        <h2 id="results-title">Wins, ties and losses</h2>
        <p>{countSentence(counts)}</p>
        <p>With {shownTests.length} comparisons a few can come out well or badly by luck.</p>
        {groups.map((group) => (
          <TestGroup
            key={group.tool ?? "shown-only-here"}
            group={group}
            notes={group.tool === "simulator" ? [usageSentence, lineup] : undefined}
          />
        ))}
        {hasSimulator ? null : (
          <>
            <p>{usageSentence}</p>
            <p>{lineup}</p>
          </>
        )}
      </section>

      <section id="season-simulator" aria-labelledby="season-simulator-title">
        <h2 id="season-simulator-title">Season simulator</h2>
        <p>
          It predicted how many wins each team had in the test seasons, given the real minutes of
          those seasons. That is not a forecast made before a season.
        </p>
        <ResultTable tests={[seasonRow]} name="Season simulator" />
        <p>{seasonZSentence(seasonTest)}</p>
        <p>{seasonRangeSentence(seasonTest)}</p>
        <p>
          These two seasons were scored twice: the second time after the ratings were refitted from
          1996-97, with the same method.
        </p>
      </section>

      <section id="coverage" aria-labelledby="coverage-title">
        <h2 id="coverage-title">How often the likely range was right</h2>
        <CoverageTable coverage={meta.coverage} />
        <p>
          The two change rows compare whole teams from one season to the next. They are not a clean
          test of a player swap.
        </p>
      </section>

      <section id="likely" aria-labelledby="likely-title">
        <h2 id="likely-title">What likely means</h2>
        <p>
          Likely between A and B means the middle 95% of what the model thinks can happen.
          {netBelow ? " In the tests real teams landed inside it less often than that, as the table shows." : ""}
        </p>
      </section>

      <section id="pulled" aria-labelledby="pulled-title">
        <h2 id="pulled-title">Pulled toward the average</h2>
        <p>{learnedPullSentence(shrink)}</p>
        <p>
          {shrinkErrorSentence(
            { before: shrink.heldout.before, after: shrink.heldout.after },
            pullVerdict,
          )}
        </p>
        {simulatorSentence === null ? null : <p>{simulatorSentence}</p>}
      </section>

      <section id="made-of" aria-labelledby="made-of-title">
        <h2 id="made-of-title">What the ratings are made of</h2>
        <p>
          The ratings use seasons from {ratings.trainSeasons[0]} to {ratings.trainSeasons[1]}. Seed{" "}
          {ratings.seed}. Built from {tierWords(ratings.tiers)}.
        </p>
        <p>
          The ratings were fitted again {count(ratings.draws)} times on resampled data; the ranges
          also include how far past projections missed. They do not include how unsure the pull
          toward the average is.
        </p>
        <p>
          {ratings.includesHeldout
            ? `The app's ratings also use the two test seasons. The tests used ratings that stop at ${ratings.testedThrough}.`
            : "The app's ratings do not use the two test seasons."}
        </p>
      </section>

      <section id="tested-before" aria-labelledby="tested-before-title">
        <h2 id="tested-before-title">Tested before</h2>
        <p>The Era machine&apos;s test players had been scored once before, for an earlier method.</p>
        <p>
          The team tools&apos; wider ranges and the pull toward the average were added after the first
          team test came out too narrow.
        </p>
        <p>
          The test seasons 2024-25 and 2025-26 were scored again after the seasons 1996-97 to
          2006-07 were added, so they are not a completely fresh test.
        </p>
      </section>

      <section id="unknown" aria-labelledby="unknown-title">
        <h2 id="unknown-title">What this does not know</h2>
        <ul className={styles.list}>
          <li>Age. One rating per player covers all seasons since the first training season.</li>
          <li>Injuries.</li>
          <li>Salaries.</li>
          <li>Coaching.</li>
          <li>How players fit together.</li>
        </ul>
      </section>
    </article>
  );
}

/** The files the testing page reads: meta.json for the results, sim.json for the lineup check, and the season index for the season test. */
async function loadTestedFiles(
  source: PageSource,
): Promise<{ meta: Meta; sim: SimFile; index: SeasonIndex }> {
  const [meta, sim, index] = await Promise.all([
    source.data.loadMeta(),
    source.data.loadSim(),
    source.data.loadSeasonIndex(),
  ]);
  return { meta, sim, index };
}

/** The testing page. It reads two files and no engine, so it has no address to keep. */
export function TestedPage({ source }: { readonly source: PageSource }) {
  return (
    <WithData load={() => loadTestedFiles(source)} loadKey="tested" minHeight={480}>
      {(files) => (
        <TestedBody
          meta={files.meta}
          lineup={lineupSentence(files.sim.lineupCheck)}
          seasonTest={files.index.test}
        />
      )}
    </WithData>
  );
}
