import { describe, expect, it } from "vitest";

import { ownMinutes, type TeamFiles } from "@/components/pages/team/teamFiles";
import type { FieldFile, Meta, PlayersFile, Slot, Team, TeamsFile } from "@/lib/data/types";

function team(id: number, roster: Slot[]): Team {
  return { id, abbr: `T${id}`, city: `City ${id}`, name: `Team ${id}`, pace: 100, roster };
}

function filesWith(teams: Team[]): TeamFiles {
  const teamsFile: TeamsFile = { season: "2025-26", teams };
  const players: PlayersFile = { players: [] } as unknown as PlayersFile;
  const field = {} as FieldFile;
  const meta = {} as Meta;
  return { players, teams: teamsFile, field, meta };
}

describe("a player's own minutes", () => {
  it("is the minutes on the one team list the player is on", () => {
    const files = filesWith([team(1, [{ playerId: 7, minutes: 24.5 }])]);
    expect(ownMinutes(files, 7)).toBe(24.5);
  });

  it("is 0 when no team list holds the player", () => {
    const files = filesWith([team(1, [{ playerId: 8, minutes: 30 }])]);
    expect(ownMinutes(files, 7)).toBe(0);
  });

  it("adds up the shares on two team lists, as James Harden's 10.6 and 18.9 make 29.5", () => {
    const files = filesWith([
      team(1, [{ playerId: 7, minutes: 10.6 }]),
      team(2, [{ playerId: 7, minutes: 18.9 }]),
    ]);
    expect(ownMinutes(files, 7)).toBe(29.5);
  });

  it("adds up the shares on three team lists and keeps whole tenths", () => {
    const files = filesWith([
      team(1, [{ playerId: 7, minutes: 0.1 }]),
      team(2, [{ playerId: 7, minutes: 0.2 }]),
      team(3, [{ playerId: 7, minutes: 12.3 }]),
    ]);
    expect(ownMinutes(files, 7)).toBe(12.6);
  });

  it("is never more than 48 minutes in a game", () => {
    const files = filesWith([
      team(1, [{ playerId: 7, minutes: 30 }]),
      team(2, [{ playerId: 7, minutes: 25 }]),
    ]);
    expect(ownMinutes(files, 7)).toBe(48);
  });
});
