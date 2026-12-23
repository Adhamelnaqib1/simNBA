import type { Player } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import type { Outcome, TradeAnswer } from "@/lib/results/types";
import { pageRosters } from "@/lib/state/pairRosters";
import { sampleSource } from "@/tests/fixtures/sampleSource";

import { sharedRosterSource } from "../simulator/sharedRoster.parts";

// Test pages only: the shared rosters with an engine that knows them. The sample engine checks a
// trade against the plain fixture, where a shared player is not on the later team's list, so it
// would refuse to send that player. The rosters are checked here, and the sample engine is asked
// about a rated player of the same fixture team in the shared player's place: its numbers are
// made up from the question, and it lists only unrated players, so no stand-in is ever named.

function isRated(player: Player | undefined): boolean {
  return player !== undefined && player.o !== null && player.d !== null;
}

/** The shared rosters' source, whose engine answers a trade that sends a shared player. */
export function sharedTradeSource(): PageSource {
  const plain = sampleSource();
  const shared = sharedRosterSource();

  async function trade(...[state, signal]: Parameters<PageSource["engine"]["trade"]>): Promise<Outcome<TradeAnswer>> {
    const [fixture, teams, players] = await Promise.all([
      plain.data.loadTeams(),
      shared.data.loadTeams(),
      shared.data.loadPlayers(),
    ]);
    const rosters = pageRosters(teams, players.players, state.a, state.b);
    const moving = new Set([...state.aOut, ...state.bOut]);
    const stranger =
      state.aOut.find((id) => !rosters.first?.some((s) => s.playerId === id)) ??
      state.bOut.find((id) => !rosters.second?.some((s) => s.playerId === id));
    if (stranger !== undefined) return { ok: false, problem: { kind: "unknown_player", playerId: stranger } };

    const known = (teamId: number | null, out: readonly number[]): number[] => {
      const listed = (fixture.teams.find((t) => t.id === teamId)?.roster ?? []).map((s) => s.playerId);
      const standIns = listed.filter((id) => !moving.has(id) && isRated(players.players.find((p) => p.id === id)));
      return out.map((id) => {
        if (listed.includes(id)) return id;
        const standIn = standIns.shift();
        if (standIn === undefined) throw new Error(`no player of team ${teamId} can stand in for player ${id}`);
        return standIn;
      });
    };
    return plain.engine.trade({ ...state, aOut: known(state.a, state.aOut), bOut: known(state.b, state.bOut) }, signal);
  }

  return { data: shared.data, engine: { ...shared.engine, trade } };
}
