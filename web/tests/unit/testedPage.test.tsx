import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import { TestedBody } from "@/components/pages/eras/TestedPage";
import type { Meta } from "@/lib/data/types";

/** The fixture's meta.json, as the exporter wrote it. */
function fixtureMeta(): Meta {
  return JSON.parse(
    readFileSync(new URL("../fixtures/data/meta.json", import.meta.url), "utf8"),
  ) as Meta;
}

/** The markup of the testing page's body, with the apostrophes React escapes put back. */
function pageMarkup(): string {
  const markup = renderToStaticMarkup(
    createElement(TestedBody, { meta: fixtureMeta(), lineup: "The lineups check passed." }),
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

describe("testing page: coverage rows", () => {
  it("names the net rating row without a first-published claim", () => {
    const markup = pageMarkup();
    expect(markup).toContain(
      "Team net rating without the error allowance and the pull toward the average",
    );
    expect(markup).not.toContain("First published");
  });
});
