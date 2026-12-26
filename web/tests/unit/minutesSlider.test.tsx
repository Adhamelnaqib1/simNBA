import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { MinutesSlider } from "@/components/ui/MinutesSlider";
import sliderStyles from "@/components/ui/MinutesSlider.module.css";

const render = (props: Record<string, unknown> = {}): string =>
  renderToStaticMarkup(
    createElement(MinutesSlider, {
      playerName: "Ana Lopez",
      minutes: 24,
      onChange: () => undefined,
      ...props,
    }),
  );

describe("MinutesSlider with its head hidden", () => {
  it("keeps the label, so a screen reader still says whose minutes these are", () => {
    expect(render({ hideHead: true })).toContain("Minutes for Ana Lopez");
  });

  it("hides the visible head by a class, not by leaving it out", () => {
    const markup = render({ hideHead: true });
    expect(markup).toContain(`class="${sliderStyles.headHidden}"`);
    expect(markup).not.toContain(`class="${sliderStyles.head}"`);
  });

  it("shows the head by default", () => {
    const markup = render();
    expect(markup).toContain(`class="${sliderStyles.head}"`);
    expect(markup).not.toContain(sliderStyles.headHidden);
  });
});
