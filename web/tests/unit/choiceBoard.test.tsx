import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { ChoiceBoard } from "@/components/board/ChoiceBoard";
import { Court } from "@/components/board/Court";
import { Tray } from "@/components/board/Tray";
import type { BoardPlayer, Placement, Zone } from "@/components/board/types";

const zones: readonly Zone[] = [
  { id: "floor", kind: "spots", label: "Floor", phrase: "the floor", places: 5 },
  { id: "bench", kind: "tray", label: "Bench", phrase: "the bench" },
];

const players: readonly BoardPlayer[] = [
  { id: 1, name: "Ada Lee", pos: "G", rated: true },
  { id: 2, name: "Ben Cole", pos: "F", rated: false },
  { id: 3, name: "Cy Dane", pos: "C", rated: true },
];

const placement: Placement = { floor: [1, null, null, null, null], bench: [2, 3] };

function render(hint: string): string {
  return renderToStaticMarkup(
    createElement(
      ChoiceBoard,
      {
        zones,
        placement,
        players,
        label: "Who goes out",
        hint,
        onChoose: () => undefined,
        onEmptyPress: () => undefined,
      },
      createElement(Court, { zone: zones[0] as Zone }),
      createElement(Tray, { zone: zones[1] as Zone, emptyText: "Nobody" }),
    ),
  );
}

describe("ChoiceBoard", () => {
  it("names the board for screen readers", () => {
    expect(render("Tap to take out.")).toContain('role="group" aria-label="Who goes out"');
  });

  it("says what a press does in the hint it was given, not the drag hint", () => {
    const markup = render("Tap to take out.");
    expect(markup).toContain("Tap to take out.");
    expect(markup).not.toContain("Tap to pick up.");
  });

  it("draws every player on the table with the full name in the spoken label", () => {
    const markup = render("Tap to take out.");
    expect(markup).toContain("Ada Lee, position G, on the top. Tap to take out.");
    expect(markup).toContain("Ben Cole, position F, no rating, on the bench. Tap to take out.");
  });

  it("shows empty places as places a press can fill, never as dragged", () => {
    const markup = render("Tap to take out.");
    expect(markup).toContain("Left wing, empty");
    expect(markup).not.toContain("data-drop");
  });

  it("renders the children the page places inside the board", () => {
    const markup = renderToStaticMarkup(
      createElement(
        ChoiceBoard,
        {
          zones,
          placement,
          players,
          label: "Who goes out",
          hint: "Tap to take out.",
          onChoose: () => undefined,
          onEmptyPress: () => undefined,
        },
        createElement("p", null, "Board child"),
      ),
    );
    expect(markup).toContain("Board child");
  });
});
