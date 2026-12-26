import { describe, expect, it } from "vitest";

import { firstVisit, loadOpening, openingOfView, ownMinutes, pickerPlayers, type TeamFiles } from "@/components/pages/team/teamFiles";
import { viewOf } from "@/components/pages/team/rosterState";
import type { FieldFile, Meta, Player, PlayersFile, SeasonTeam, Slot, Team, TeamsFile } from "@/lib/data/types";
import type { TeamState } from "@/lib/state/url";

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

describe("a player's minutes in the season a team is from", () => {
  it("are the minutes in that season's rosters when he is on one of them", () => {
    const files = filesWith([team(1, [{ playerId: 7, minutes: 24.5 }])]);
    expect(ownMinutes(files, 7, [team(9, [{ playerId: 7, minutes: 30 }])])).toBe(30);
  });

  it("come from teams.json when the season's rosters do not hold him", () => {
    const files = filesWith([team(1, [{ playerId: 7, minutes: 24.5 }])]);
    expect(ownMinutes(files, 7, [team(9, [{ playerId: 8, minutes: 30 }])])).toBe(24.5);
  });
});

describe("the team the first visit opens", () => {
  const ROSTER_FILE: TeamFiles = { ...filesWith([team(2, []), team(5, [])]), teams: { season: "2026-27", asOf: "2026-12-26", teams: [team(2, []), team(5, [])] } };

  it("is the franchise field.json picks, in the season of teams.json (the season in progress)", () => {
    const field = {
      seasons: [
        { season: "2025-26", teamId: 2, abbr: "T2", name: "Team 2", net: 9, ortg: 0, drtg: 0 },
        { season: "2025-26", teamId: 5, abbr: "T5", name: "Team 5", net: 3, ortg: 0, drtg: 0 },
      ],
    } as FieldFile;
    expect(firstVisit({ ...ROSTER_FILE, field })).toEqual({ season: "2026-27", teamId: 2 });
  });

  it("is the first team of teams.json when the franchise field.json picks is not there", () => {
    const field = {
      seasons: [{ season: "2025-26", teamId: 99, abbr: "XX", name: "Nobody", net: 9, ortg: 0, drtg: 0 }],
    } as FieldFile;
    expect(firstVisit({ ...ROSTER_FILE, field })).toEqual({ season: "2026-27", teamId: 2 });
  });
});

describe("a page seeds a new editor from the last view", () => {
  it("rebuilds the same roster, teams and places, and keeps an empty floor empty", () => {
    const OKC: SeasonTeam = { ...team(1, [{ playerId: 7, minutes: 30 }]), conf: "West", record: null };
    const roster = {
      team: 1,
      season: "2012-13",
      slots: [{ playerId: 7, minutes: 30 }],
      placement: { floor: [null, null, null, null, null], bench: [7] },
      note: { message: "", deltas: {} },
    };
    const opening = openingOfView(viewOf(roster, [OKC]));
    expect(opening.roster).toEqual(roster);
    expect(opening.teams).toEqual([OKC]);
    expect(opening.dropped).toEqual([]);
  });
});

describe("the state a page opens with", () => {
  const TEAM_2012: Team = team(1, [{ playerId: 7, minutes: 30 }, { playerId: 8, minutes: 18 }]);
  const OTHER_2012: Team = team(2, [{ playerId: 9, minutes: 24 }]);
  const FIRST_2025: Team = team(5, [{ playerId: 7, minutes: 12 }]);
  const seasons: Record<string, readonly Team[]> = {
    "2012-13": [TEAM_2012, OTHER_2012],
    "2025-26": [FIRST_2025],
  };
  const loadTeams = async (season: string): Promise<readonly SeasonTeam[]> => {
    const list = seasons[season];
    if (list === undefined) throw new Error(`no ${season}`);
    return list.map((t) => ({ ...t, conf: "East", record: null }));
  };
  const withField = (): TeamFiles => ({
    ...filesWith([team(5, []), team(1, []), team(2, [])]),
    field: {
      seasons: [
        { season: "2025-26", teamId: 5, abbr: "T5", name: "Team 5", net: 6, ortg: 0, drtg: 0 },
      ],
    } as FieldFile,
  });
  const link = (team: number | null, season: string | null, floor: number[] = []): TeamState => ({
    team,
    season,
    slots: [],
    floor,
  });

  it("is the linked team in the linked season, with that season's roster", async () => {
    const opening = await loadOpening(withField(), link(1, "2012-13"), loadTeams);
    expect(opening?.roster.season).toBe("2012-13");
    expect(opening?.roster.team).toBe(1);
    expect(opening?.roster.slots).toEqual(TEAM_2012.roster);
    expect(opening?.teams.map((t) => t.id)).toEqual([1, 2]);
    expect(opening?.dropped).toEqual([]);
  });

  it("is the first visit's team, with one sentence, when the linked team did not play that year", async () => {
    const opening = await loadOpening(withField(), link(2, "2025-26"), loadTeams);
    expect(opening?.roster.season).toBe("2025-26");
    expect(opening?.roster.team).toBe(5);
    expect(opening?.dropped).toHaveLength(1);
    expect(opening?.dropped[0]).toContain("did not play in 2025-26");
  });

  it("says which team is shown instead and that the link's players were left out, in plain words", async () => {
    const linkWithPlayers: TeamState = { team: 2, season: "2025-26", slots: [{ playerId: 7, minutes: 30 }], floor: [7] };
    const opening = await loadOpening(withField(), linkWithPlayers, loadTeams);
    expect(opening?.dropped).toEqual([
      "City 2 Team 2 did not play in 2025-26, so City 5 Team 5 is shown instead. The players in the link were left out.",
    ]);
  });

  it("uses the 2025-26 season when the link names a team and no season, not the season in progress", async () => {
    // teams.json is for 2026-27 here, so a fallback to it would be a different season from 2025-26.
    const inProgress = { ...withField(), teams: { ...withField().teams, season: "2026-27" } };
    const asked: string[] = [];
    const recording = async (season: string): Promise<readonly SeasonTeam[]> => {
      asked.push(season);
      return [{ ...team(1, []), conf: "East", record: null }];
    };
    const opening = await loadOpening(inProgress, link(1, null), recording);
    expect(asked[0]).toBe("2025-26");
    expect(opening?.roster.season).toBe("2025-26");
  });

  it("is the first visit's team, the franchise that is best in the newest full season, in the season of teams.json, when the link names no team", async () => {
    const opening = await loadOpening(withField(), link(null, null), loadTeams);
    expect(opening?.roster.season).toBe("2025-26");
    expect(opening?.roster.team).toBe(5);
    expect(opening?.dropped).toEqual([]);
  });

  it("is undefined when the team is not in the season and there is no team to fall back to", async () => {
    const empty = { ...withField(), field: { seasons: [] } as FieldFile, teams: { ...withField().teams, teams: [] } };
    const opening = await loadOpening(empty, link(7, "2012-13"), loadTeams);
    expect(opening).toBeUndefined();
  });
});

describe("a franchise that moved keeps its id", () => {
  it("opens the 2007-08 team with the name it had that year, from the one id it shares with today's team", async () => {
    const OKC_ID = 1610612760;
    const files = filesWith([{ ...team(OKC_ID, []), city: "Oklahoma City", name: "Thunder" }]);
    const seattle: SeasonTeam = {
      ...team(OKC_ID, [{ playerId: 7, minutes: 30 }]),
      city: "Seattle",
      name: "SuperSonics",
      conf: "West",
      record: { w: 31, l: 51 },
    };
    const loadTeams = async (season: string): Promise<readonly SeasonTeam[]> => {
      if (season !== "2007-08") throw new Error(`no ${season}`);
      return [seattle];
    };
    const opening = await loadOpening(files, { team: OKC_ID, season: "2007-08", slots: [], floor: [] }, loadTeams);
    expect(opening?.roster.season).toBe("2007-08");
    expect(opening?.roster.team).toBe(OKC_ID);
    expect(opening?.teams.find((t) => t.id === OKC_ID)?.name).toBe("SuperSonics");
    expect(opening?.dropped).toEqual([]);
  });
});
