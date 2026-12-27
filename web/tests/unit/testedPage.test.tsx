import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import { TestedBody } from "@/components/pages/eras/TestedPage";
import { countSentence, seasonTestRow, tallies } from "@/components/pages/eras/testedLogic";
import type { Meta, SeasonIndex } from "@/lib/data/types";

/** The fixture's meta.json, as the exporter wrote it. */
function fixtureMeta(): Meta {
  return JSON.parse(
    readFileSync(new URL("../fixtures/data/meta.json", import.meta.url), "utf8"),
  ) as Meta;
}

/** The season simulator's test as seasons/index.json holds it: a miss of 9.8 wins against 12.7. */
const SEASON_TEST: SeasonIndex["test"] = {
  rmse: 9.8,
  baselineRmse: 12.7,
  z: 2.57,
  verdict: "beats",
  n: 60,
  held: 54,
  heldout: "Test seasons 2024-25 and 2025-26",
};

/** The markup of the testing page's body, with the apostrophes React escapes put back. */
function pageMarkup(): string {
  const markup = renderToStaticMarkup(
    createElement(TestedBody, {
      meta: fixtureMeta(),
      lineup: "The lineups check passed.",
      seasonTest: SEASON_TEST,
    }),
  );
  return markup.replace(/&#x27;/g, "'");
}

/** The markup of one section of the page, from its id to its closing tag. */
function section(markup: string, id: string): string {
  const start = markup.indexOf(`id="${id}"`);
  expect(start, `section ${id}`).toBeGreaterThanOrEqual(0);
  return markup.slice(start, markup.indexOf("</section>", start));
}

describe("testing page: tested before", () => {
  it("says the test seasons were scored again once the older seasons were added", () => {
    const tested = section(pageMarkup(), "tested-before");
    expect(tested).toContain(
      "<p>The test seasons 2024-25 and 2025-26 were scored again after the seasons 1996-97 to " +
        "2006-07 were added, so they are not a completely fresh test.</p>",
    );
  });
});

describe("testing page: the tally counts the season row", () => {
  it("counts the season simulator's row with the comparisons the page shows", () => {
    const meta = fixtureMeta();
    const shown = [...meta.tests, seasonTestRow(SEASON_TEST)];
    const markup = pageMarkup();
    // The tally and the comparison count come from the rows shown, so the season row is in both.
    expect(markup).toContain(`<p>${countSentence(tallies(shown))}</p>`);
    expect(markup).toContain(
      `With ${shown.length} comparisons a few can come out well or badly by luck.`,
    );
  });
});

describe("testing page: season simulator", () => {
  it("says what was predicted, against which baseline, and how the result reads", () => {
    const seasons = section(pageMarkup(), "season-simulator");
    expect(seasons).toContain('<h2 id="season-simulator-title">Season simulator</h2>');
    expect(seasons).toContain(
      "It predicted how many wins each team had in the test seasons, given the real minutes of those seasons. " +
        "That is not a forecast made before a season.",
    );
    expect(seasons).toContain("Last season's win share");
    expect(seasons).toContain(
      "Typical miss in wins (RMSE), lower is better, Test seasons 2024-25 and 2025-26",
    );
    expect(seasons).toContain("Beats");
    expect(seasons).toContain("The gap is 2.6 standard errors, and a clear difference needs 1.96.");
    expect(seasons).toContain("54 of 60 real win totals (90%) were inside the 95% range.");
  });

  it("says the two seasons were scored twice, the second time after the 1996-97 refit", () => {
    expect(section(pageMarkup(), "season-simulator")).toContain(
      "These two seasons were scored twice: the second time after the ratings were refitted from 1996-97, " +
        "with the same method.",
    );
  });
});

describe("testing page: coverage rows", () => {
  it("names the net rating row without a first-published claim", () => {
    const markup = pageMarkup();
    expect(markup).toContain(
      "Team net rating without the error allowance and the pull toward the average",
    );
    expect(markup).not.toContain("First published");
  });
});
