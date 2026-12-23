import type { PlayersFile, Slot, TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// Test pages only: a sample source whose one team has more players than the fixture gives it. The
// first new player is named for a long name, so the boards and the lists are checked with it. The
// new players are unrated and play no minutes, so the team still adds up to 240.

export const LONG_NAME = "Giannis Antetokounmpo";

/** The fixture's team with a roster of `size` players, the first extra one named LONG_NAME. */
function growRoster(
  teams: TeamsFile,
  players: PlayersFile,
  teamId: number,
  size: number,
): { teams: TeamsFile; players: PlayersFile } {
  const team = teams.teams.find((t) => t.id === teamId);
  const template = players.players[0];
  if (team === undefined || template === undefined) return { teams, players };
  const grown = [...players.players];
  const roster = [...team.roster];
  let nextId = Math.max(...players.players.map((p) => p.id)) + 1;
  while (roster.length < size) {
    const name = roster.length === team.roster.length ? LONG_NAME : `Reserve ${nextId}`;
    grown.push({ ...template, id: nextId, name, draw: null, o: null, d: null, poss: null, usg: null, shot: null });
    roster.push({ playerId: nextId, minutes: 0 });
    nextId += 1;
  }
  return {
    teams: { ...teams, teams: teams.teams.map((t) => (t.id === teamId ? { ...t, roster } : t)) },
    players: { ...players, players: grown },
  };
}

/**
 * A sample source whose team `teamId` has `size` players on its roster and in the player list. The
 * sample engine only knows the fixture's players, so the questions it is asked name only those; the
 * new players play no minutes, so the answer is the same one the fixture team gives.
 */
export function longRosterSource(teamId: number, size: number): PageSource {
  const base = sampleSource();
  const fixtureIds = async (): Promise<Set<number>> =>
    new Set((await base.data.loadPlayers()).players.map((p) => p.id));
  const onlyFixture = async (ids: Set<number>, slots: readonly Slot[]): Promise<Slot[]> =>
    slots.filter((s) => ids.has(s.playerId));
  return {
    engine: {
      ...base.engine,
      simulate: async (state, signal) => {
        const ids = await fixtureIds();
        const home = { ...state.home, slots: await onlyFixture(ids, state.home.slots) };
        const away = { ...state.away, slots: await onlyFixture(ids, state.away.slots) };
        return base.engine.simulate({ ...state, home, away }, signal);
      },
    },
    data: {
      ...base.data,
      loadTeams: async () => growRoster(await base.data.loadTeams(), await base.data.loadPlayers(), teamId, size).teams,
      loadPlayers: async () => growRoster(await base.data.loadTeams(), await base.data.loadPlayers(), teamId, size).players,
    },
  };
}
