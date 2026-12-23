import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { TestNote } from "@/components/ui/TestNote";

/** Markup with the apostrophes React writes as entities put back, so sentences read as typed. */
const text = (markup: string): string => markup.replace(/&#x27;/g, "'");

describe("TestNote", () => {
  it("says which season the one rating starts from, and that age is not counted", () => {
    const markup = text(
      renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"], ratingFrom: "2007-08" })),
    );
    expect(markup).toContain(
      "One rating covers all of a player's seasons since 2007-08. Age is not counted.",
    );
  });

  it("keeps the estimate sentence first and the tiers in the same paragraph", () => {
    const markup = text(
      renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"], ratingFrom: "2007-08" })),
    );
    expect(markup).toMatch(
      /This is an estimate\.<\/strong> Built from [^<]+\. One rating covers all/,
    );
  });

  it("adds no rating sentence when the page does not give a first season", () => {
    const markup = text(renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"] })));
    expect(markup).not.toContain("One rating covers");
    expect(markup).toContain("This is an estimate.");
  });
});
