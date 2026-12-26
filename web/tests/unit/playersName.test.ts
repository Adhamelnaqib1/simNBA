import { describe, expect, it } from "vitest";

import { playersName } from "@/components/pages/team/PlayersSection";

describe("the name of a Players region", () => {
  it("names each editor's region after its side, so two on one page are told apart", () => {
    expect(playersName("Home team")).toBe("Players, home team");
    expect(playersName("Away team")).toBe("Players, away team");
  });

  it("keeps the plain name when the editor has no side name", () => {
    expect(playersName("Team")).toBe("Players");
  });
});
