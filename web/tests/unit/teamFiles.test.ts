import { describe, expect, it } from "vitest";

import { ownMinutes, pickerPlayers, type TeamFiles } from "@/components/pages/team/teamFiles";
import type { FieldFile, Meta, Player, PlayersFile, Slot, Team, TeamsFile } from "@/lib/data/types";

function team(id: number, roster: Slot[]): Team {
  return { id, abbr: `T${id}`, city: `City ${id}`, name: `Team ${id}`, pace: 100, roster };
}

function filesWith(teams: Team[]): TeamFiles {
  const teamsFile: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams };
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

describe("the picker lines tell two players of one name apart", () => {
  const player = (id: number, pos: Player["pos"], lastSeason: string): Player =>
    ({ id, name: "Chris Smith", pos, lastSeason, teams: [], draw: id }) as unknown as Player;

  it("gives a shared name with no position the 'no position listed' line", () => {
    const lines = pickerPlayers([player(1, null, "2025-26"), player(2, "G", "2024-25")], new Set());
    expect(lines.map((p) => p.detail)).toEqual([
      "no position listed, last played 2025-26",
      "G, last played 2024-25",
    ]);
  });

  it("keeps 'no position' for a name only one player has", () => {
    const lone = { ...player(3, null, "2025-26"), name: "Only One" };
    expect(pickerPlayers([lone], new Set())[0]?.detail).toBe(
      "no position, last played 2025-26",
    );
  });
});
