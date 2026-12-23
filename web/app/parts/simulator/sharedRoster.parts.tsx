import type { Player, PlayersFile, TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// Test pages only: two of the fixture's Halvard players (team 4) are also on Northfield's list (team 1),
// with 0 minutes there, and their teams end on Northfield. Each counts for Northfield only, so the
// pages' shared-player line and the boards without a doubled player are checked with them.

const EARLIER_TEAM = 4;
const LATER_TEAM = 1;
const SHARED_COUNT = 2;

/** The fixture with the first players of the earlier team also on the later team's list. */
function withShared(teams: TeamsFile, players: PlayersFile): { teams: TeamsFile; players: PlayersFile } {
  const earlier = teams.teams.find((t) => t.id === EARLIER_TEAM);
  const shared = (earlier?.roster ?? []).slice(0, SHARED_COUNT).map((s) => s.playerId);
  return {
    teams: {
      ...teams,
      teams: teams.teams.map((t) =>
        t.id === LATER_TEAM
          ? { ...t, roster: [...t.roster, ...shared.map((playerId) => ({ playerId, minutes: 0 }))] }
          : t,
      ),
    },
    players: {
      ...players,
      players: players.players.map((p): Player => (shared.includes(p.id) ? { ...p, teams: [EARLIER_TEAM, LATER_TEAM] } : p)),
    },
  };
}

/** A sample source whose fixture pair (Halvard, Northfield) shares players, as the 2025-26 export does. */
export function sharedRosterSource(): PageSource {
  const base = sampleSource();
  const both = async (): Promise<{ teams: TeamsFile; players: PlayersFile }> =>
    withShared(await base.data.loadTeams(), await base.data.loadPlayers());
  return {
    engine: base.engine,
    data: {
      ...base.data,
      loadTeams: async () => (await both()).teams,
      loadPlayers: async () => (await both()).players,
    },
  };
}
