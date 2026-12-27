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
    expect(markup).toMatch(
      /One rating covers all of a player's seasons since <span class="[^"]+">2007-08<\/span>\. Age is not counted\./,
    );
  });

  it("keeps the season on one line, so it never breaks at its hyphen", () => {
    const markup = text(
      renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"], ratingFrom: "2007-08" })),
    );
    expect(markup).toMatch(/<span class="[^"]+">2007-08<\/span>/);
  });

  it("keeps the estimate sentence first and the tiers in the same paragraph", () => {
    const markup = text(
      renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"], ratingFrom: "2007-08" })),
    );
    expect(markup).toMatch(
      /This is an estimate\.<\/strong> Built from [^<]+\. One rating covers all/,
    );
  });

  it("links to the testing page, or to a section of it when a page names one", () => {
    const plain = text(renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"] })));
    expect(plain).toMatch(/href="\/tested\/?"/);
    const section = text(
      renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"], testedHref: "/tested/#season-simulator" })),
    );
    expect(section).toMatch(/href="\/tested\/?#season-simulator"/);
    expect(section).not.toMatch(/href="\/tested\/?"/);
  });

  it("adds no rating sentence when the page does not give a first season", () => {
    const markup = text(renderToStaticMarkup(createElement(TestNote, { tiers: ["pbp"] })));
    expect(markup).not.toContain("One rating covers");
    expect(markup).toContain("This is an estimate.");
  });
});
