import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { PageHead } from "@/components/pages/frame/PageHead";
import headStyles from "@/components/pages/frame/PageHead.module.css";
import { Button } from "@/components/ui/Button";

const count = (markup: string, text: string): number => markup.split(text).length - 1;

describe("PageHead actions", () => {
  it("gives the main button a row of its own, apart from the quiet ones", () => {
    const markup = renderToStaticMarkup(
      createElement(
        PageHead,
        { title: "Team" },
        createElement(Button, null, "Change team"),
        createElement(Button, null, "Copy link"),
        createElement(Button, { variant: "main" }, "Add player"),
      ),
    );
    expect(count(markup, `class="${headStyles.main}"`)).toBe(1);
    expect(markup).toContain(`class="${headStyles.main}"><button`);
    expect(count(markup, `class="${headStyles.quiet}"`)).toBe(2);
  });

  it("has no main row when the page has no main button", () => {
    const markup = renderToStaticMarkup(
      createElement(PageHead, { title: "Team" }, createElement(Button, null, "Change team")),
    );
    expect(markup).not.toContain(headStyles.main);
    expect(count(markup, `class="${headStyles.quiet}"`)).toBe(1);
  });

  it("keeps the order the buttons were given in", () => {
    const markup = renderToStaticMarkup(
      createElement(
        PageHead,
        { title: "Swap" },
        createElement(Button, null, "Change team"),
        createElement(Button, { variant: "main" }, "Keep this swap"),
        createElement(Button, null, "Copy link"),
      ),
    );
    expect(markup.indexOf("Change team")).toBeLessThan(markup.indexOf("Keep this swap"));
    expect(markup.indexOf("Keep this swap")).toBeLessThan(markup.indexOf("Copy link"));
  });
});
