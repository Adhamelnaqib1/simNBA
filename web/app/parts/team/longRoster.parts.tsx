// Test pages only. A sample source in which every team has `size` players; the fixture teams have 11.
// The first new player of each team is named LONG_NAME, so a long name is checked in lists and boards.
// The new players are unrated and play no minutes, so each team still adds up to 240. The sample
// engine only knows the fixture's players, so the new ones are left out of every question it gets.

import type { PlayersFile, Slot, TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import { sampleTeams } from "./wholeTenths.parts";

export const LONG_NAME = "Giannis Antetokounmpo";

/** The fixture's teams and players, with every roster grown to `size` players. */
function grow(teams: TeamsFile, players: PlayersFile, size: number): { teams: TeamsFile; players: PlayersFile } {
  const template = players.players[0];
  if (template === undefined) throw new Error("the fixture has no player to copy");
  const grown = [...players.players];
  let nextId = Math.max(...players.players.map((p) => p.id)) + 1;
  const newTeams = teams.teams.map((team) => {
    const roster = [...team.roster];
    while (roster.length < size) {
      const name = roster.length === team.roster.length ? LONG_NAME : `Reserve ${nextId}`;
      grown.push({ ...template, id: nextId, name, draw: null, o: null, d: null, poss: null, usg: null, shot: null });
      roster.push({ playerId: nextId, minutes: 0 });
      nextId += 1;
    }
    return { ...team, roster };
  });
  return { teams: { ...teams, teams: newTeams }, players: { ...players, players: grown } };
}

/** A sample source in which every team has `size` players on its roster and in the player list. */
export function longRosterSource(size: number): PageSource {
  const base = sampleTeams();
  const grownFiles = async () => grow(await base.data.loadTeams(), await base.data.loadPlayers(), size);
  const fixtureOnly = async <S extends { readonly slots: readonly Slot[] }>(state: S): Promise<S> => {
    const known = new Set((await base.data.loadPlayers()).players.map((p) => p.id));
    return { ...state, slots: state.slots.filter((slot) => known.has(slot.playerId)) };
  };
  return {
    engine: {
      ...base.engine,
      team: async (state, signal) => base.engine.team(await fixtureOnly(state), signal),
      swap: async (state, signal) => base.engine.swap(await fixtureOnly(state), signal),
      simulate: async (state, signal) =>
        base.engine.simulate({ ...state, home: await fixtureOnly(state.home), away: await fixtureOnly(state.away) }, signal),
    },
    data: {
      ...base.data,
      // The season files hold the same grown rosters, so the team builder opens a grown team from any season.
      loadSeason: async (season: string) => {
        const [file, grown] = await Promise.all([base.data.loadSeason(season), grownFiles()]);
        const rosters = new Map(grown.teams.teams.map((team) => [team.id, team.roster] as const));
        return { ...file, teams: file.teams.map((team) => ({ ...team, roster: rosters.get(team.id) ?? team.roster })) };
      },
      loadTeams: async () => (await grownFiles()).teams,
      loadPlayers: async () => (await grownFiles()).players,
    },
  };
}
