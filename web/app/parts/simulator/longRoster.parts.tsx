import type { PlayersFile, Slot, Team, TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// Test pages only: a sample source whose one team has more players than the fixture gives it, in
// teams.json and in every season file. The first new player is named for a long name, so the boards
// and the lists are checked with it. The new players are unrated and play no minutes, so the team
// still adds up to 240.

export const LONG_NAME = "Giannis Antetokounmpo";

interface Growth {
  readonly players: PlayersFile;
  /** The slots the team gains, in the order the new players were added. */
  readonly added: Slot[];
  readonly nextId: number;
}

/** The player list with the new players of one team added, and the slots they take on its roster. */
function growPlayers(players: PlayersFile, team: Team | undefined, size: number): Growth {
  const template = players.players[0];
  if (team === undefined || template === undefined) return { players, added: [], nextId: 0 };
  const grown = [...players.players];
  const added: Slot[] = [];
  let nextId = Math.max(...players.players.map((p) => p.id)) + 1;
  while (team.roster.length + added.length < size) {
    const name = added.length === 0 ? LONG_NAME : `Reserve ${nextId}`;
    grown.push({ ...template, id: nextId, name, draw: null, o: null, d: null, poss: null, usg: null, shot: null });
    added.push({ playerId: nextId, minutes: 0 });
    nextId += 1;
  }
  return { players: { ...players, players: grown }, added, nextId };
}

/** The team with the new slots on its roster, or the team as it was when it is not `teamId`. */
function growTeam<T extends Team>(team: T, teamId: number, added: readonly Slot[]): T {
  return team.id === teamId ? { ...team, roster: [...team.roster, ...added] } : team;
}

/**
 * A sample source whose team `teamId` has `size` players on its roster, in teams.json, in every season
 * file, and in the player list. The sample engine only knows the fixture's players, so the questions
 * it is asked name only those; the new players play no minutes, so the answer is the fixture team's.
 */
export function longRosterSource(teamId: number, size: number): PageSource {
  const base = sampleSource();
  const grownPlayers = async (): Promise<Growth> => {
    const teams = await base.data.loadTeams();
    const team = teams.teams.find((t) => t.id === teamId);
    return growPlayers(await base.data.loadPlayers(), team, size);
  };
  const grownTeams = async (): Promise<TeamsFile> => {
    const growth = await grownPlayers();
    const teams = await base.data.loadTeams();
    return { ...teams, teams: teams.teams.map((t) => growTeam(t, teamId, growth.added)) };
  };
  return {
    engine: {
      ...base.engine,
      simulate: async (state, signal) => {
        const ids = new Set((await base.data.loadPlayers()).players.map((p) => p.id));
        const onlyFixture = (slots: readonly Slot[]): Slot[] => slots.filter((s) => ids.has(s.playerId));
        const home = { ...state.home, slots: onlyFixture(state.home.slots) };
        const away = { ...state.away, slots: onlyFixture(state.away.slots) };
        return base.engine.simulate({ ...state, home, away }, signal);
      },
    },
    data: {
      ...base.data,
      loadTeams: async () => grownTeams(),
      loadPlayers: async () => (await grownPlayers()).players,
      loadSeason: async (season) => {
        const file = await base.data.loadSeason(season);
        const growth = await grownPlayers();
        return { ...file, teams: file.teams.map((t) => growTeam(t, teamId, growth.added)) };
      },
    },
  };
}
