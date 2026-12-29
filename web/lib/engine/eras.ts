/**
 * The system-fit and era answers: a player's style factors from fit.json, and his rates moved from
 * one season's league to another's. Every check runs before a file is asked for, where it can, and
 * before any number is worked out. The maths is lib/model's; nothing here is a formula of its own.
 */
import type { DataLoaders } from "@/lib/data/load";
import { checkNotAborted, incomplete, untilAborted } from "@/lib/engine/shared";
import { scaleRowsToMinutes, seasonMinutesPerGame, translateSeason } from "@/lib/model/era";
import { fitFactors } from "@/lib/model/fit";
import type { Engine, FitAnswer, EraAnswer, Outcome } from "@/lib/results/types";
import type { EraState, FitState } from "@/lib/state/url";

/** The system fit and era answers, over the data files the loaders give. */
export function createErasEngine(data: DataLoaders): Pick<Engine, "fit" | "era"> {
  return {
    fit: async (state: FitState, signal: AbortSignal): Promise<Outcome<FitAnswer>> => {
      checkNotAborted(signal);
      const player = state.player;
      const team = state.team;
      if (player === null || team === null) return incomplete();
      const [meta, players, fitFile] = await untilAborted(
        Promise.all([data.loadMeta(), data.loadPlayers(), data.loadFit()]),
        signal,
      );
      checkNotAborted(signal);
      if (!players.players.some((p) => p.id === player)) {
        return { ok: false, problem: { kind: "unknown_player", playerId: player } };
      }
      if (!fitFile.players.some((p) => p.playerId === player)) {
        return { ok: false, problem: { kind: "no_player_data", playerId: player } };
      }
      // Every team of the league is in fit.json. One that is not is a broken export, not a choice.
      if (!fitFile.teams.some((t) => t.teamId === team)) {
        throw new RangeError(`fit.json has no team ${team}: the export is broken`);
      }
      const stats = fitFactors(fitFile, player, team);
      if (stats === null) throw new RangeError(`fit.json has no entry for player ${player}, team ${team}`);
      return { ok: true, value: { tiers: meta.provenance.fit.tiers, stats } };
    },

    era: async (state: EraState, signal: AbortSignal): Promise<Outcome<EraAnswer>> => {
      checkNotAborted(signal);
      const player = state.player;
      const from = state.from;
      const to = state.to;
      if (player === null || from === null || to === null) return incomplete();
      const [meta, index, eraPlayers] = await untilAborted(
        Promise.all([data.loadMeta(), data.loadEraIndex(), data.loadEraPlayers()]),
        signal,
      );
      checkNotAborted(signal);
      const known = eraPlayers.players.find((p) => p.id === player);
      if (known === undefined) {
        return { ok: false, problem: { kind: "unknown_player", playerId: player } };
      }
      for (const season of [from, to]) {
        if (!index.seasons.includes(season)) {
          throw new RangeError(`${season} is not in the era data`);
        }
      }
      // The player's seasons are positions in the index. Not in the start season: he has no
      // record to translate, so no season file is asked for.
      if (!known.seasons.includes(index.seasons.indexOf(from))) {
        return { ok: false, problem: { kind: "did_not_play", playerId: player, season: from } };
      }
      const row = await untilAborted(data.loadEraSeason(from), signal);
      checkNotAborted(signal);
      const per36 = translateSeason(row, player, to, index);
      if (per36 === null) {
        return { ok: false, problem: { kind: "did_not_play", playerId: player, season: from } };
      }
      // The rates are per 36; the page shows them per game at the minutes the player really played.
      const minutesPerGame = seasonMinutesPerGame(row, player);
      const rows = scaleRowsToMinutes(per36, minutesPerGame);
      return {
        ok: true,
        value: { tiers: meta.provenance.era.tiers, minutesPerGame, rows },
      };
    },
  };
}
