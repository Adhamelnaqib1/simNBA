/**
 * The rosters of a pair of teams, with a player who played for both counted only for the later
 * team. The real-export block reads the site folder named by SIMNBA_SITE_DATA.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import type {
  Player,
  PlayersFile,
  Slot,
  Team,
  TeamsFile,
} from "@/lib/data/types";
import { dropShared, pageRosters, pairRosters } from "@/lib/state/pairRosters";
import { totalMinutes } from "@/lib/state/minutes";

const FIXTURE_DIR = fileURLToPath(
  new URL("../fixtures/data/", import.meta.url),
);
const REAL_DIR = process.env.SIMNBA_SITE_DATA;

const SAMPLE_PLAYER: Player = (
  JSON.parse(readFileSync(`${FIXTURE_DIR}players.json`, "utf8")) as PlayersFile
).players[0] as Player;

/** A player with the given id and teams (latest last). Every other field comes from the fixture. */
function player(id: number, teams: number[]): Player {
  return { ...SAMPLE_PLAYER, id, teams };
}

function team(id: number, roster: Slot[]): Team {
  return {
    id,
    abbr: `T${id}`,
    city: `City ${id}`,
    name: `Team ${id}`,
    pace: 100,
    roster,
  };
}

/** Slots for ids 1..n, each with the given minutes. */
function slotsOf(ids: readonly number[], minutes: number): Slot[] {
  return ids.map((playerId) => ({ playerId, minutes }));
}

/** Two teams of ten players each, total 240.0, nobody above 48.0. */
const EVEN = (ids: readonly number[]): Slot[] => slotsOf(ids, 24);

describe("pairRosters", () => {
  it("returns both rosters as the same objects when no player is on both", () => {
    const first = team(1, EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
    const second = team(2, EVEN([11, 12, 13, 14, 15, 16, 17, 18, 19, 20]));
    const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
    const players = [
      ...Array.from({ length: 20 }, (_, i) => player(i + 1, [i < 10 ? 1 : 2])),
    ];

    const pair = pairRosters(teams, players, 1, 2);

    expect(pair.shared).toEqual([]);
    expect(pair.first).toBe(first.roster);
    expect(pair.second).toBe(second.roster);
  });

  it("drops a shared player from the earlier team, and keeps 240.0", () => {
    const first = team(1, EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
    const second = team(2, EVEN([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]));
    const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
    const players = [player(10, [1, 2])];

    const pair = pairRosters(teams, players, 1, 2);

    expect(pair.shared).toEqual([{ playerId: 10, keptBy: 2 }]);
    expect(pair.first.map((s) => s.playerId)).not.toContain(10);
    expect(pair.second.map((s) => s.playerId)).toContain(10);
    expect(totalMinutes(pair.first)).toBeCloseTo(240, 9);
    expect(totalMinutes(pair.second)).toBeCloseTo(240, 9);
    expect(Math.max(...pair.first.map((s) => s.minutes))).toBeLessThanOrEqual(
      48,
    );
  });

  it("gives the same owner whichever order the pair is asked in", () => {
    const first = team(1, EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
    const second = team(2, EVEN([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]));
    const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
    const players = [player(10, [1, 2])];

    const reversed = pairRosters(teams, players, 2, 1);

    expect(reversed.shared).toEqual([{ playerId: 10, keptBy: 2 }]);
    expect(reversed.second.map((s) => s.playerId)).not.toContain(10);
    expect(reversed.first.map((s) => s.playerId)).toContain(10);
  });

  it("removes six shared players in roster order, each kept by the later team, and keeps 240.0", () => {
    const shared = [1, 2, 3, 4, 5, 6];
    const first = team(1, slotsOf([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 20));
    const second = team(
      2,
      slotsOf([1, 2, 3, 4, 5, 6, 21, 22, 23, 24, 25, 26], 20),
    );
    const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
    const players = shared.map((id) => player(id, [1, 2]));

    const pair = pairRosters(teams, players, 1, 2);

    expect(pair.shared).toEqual(
      shared.map((playerId) => ({ playerId, keptBy: 2 })),
    );
    const firstIds = pair.first.map((s) => s.playerId);
    expect(firstIds).toEqual([7, 8, 9, 10, 11, 12]);
    expect(new Set(firstIds).size).toBe(firstIds.length);
    expect(pair.second).toBe(second.roster);
    expect(totalMinutes(pair.first)).toBeCloseTo(240, 9);
    for (const slot of pair.first) expect(slot.minutes).toBeLessThanOrEqual(48);
  });

  it("keeps a player with the later team when the pair lists that team first", () => {
    const first = team(1, EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
    const second = team(2, EVEN([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]));
    const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
    const players = [player(10, [2, 1])];

    const pair = pairRosters(teams, players, 1, 2);

    expect(pair.shared).toEqual([{ playerId: 10, keptBy: 1 }]);
    expect(pair.first.map((s) => s.playerId)).toContain(10);
    expect(pair.second.map((s) => s.playerId)).not.toContain(10);
  });

  it("throws a RangeError when a shared player's teams lack one of the two teams", () => {
    const first = team(1, EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
    const second = team(2, EVEN([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]));
    const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
    const players = [player(10, [3])];

    const pair = () => pairRosters(teams, players, 1, 2);
    expect(pair).toThrow(RangeError);
    expect(pair).toThrow("Player 10 is on the rosters of teams 1 and 2, but the player's teams are [3].");
  });
});

describe.skipIf(REAL_DIR === undefined)(
  "pairRosters over the real export",
  () => {
    const read = <T>(file: string): T =>
      JSON.parse(readFileSync(`${REAL_DIR ?? ""}/${file}`, "utf8")) as T;

    it("gives 240.0 a side, five players or more, no player twice and no one above 48.0, for all 435 pairs in both orders", () => {
      expect(existsSync(`${REAL_DIR ?? ""}/teams.json`)).toBe(true);
      const teams = read<TeamsFile>("teams.json");
      const players = read<PlayersFile>("players.json").players;
      let sharedTotal = 0;
      let pairs = 0;

      for (const a of teams.teams) {
        for (const b of teams.teams) {
          if (a.id >= b.id) continue;
          for (const [x, y] of [
            [a.id, b.id],
            [b.id, a.id],
          ] as const) {
            const pair = pairRosters(teams, players, x, y);
            const firstIds = pair.first.map((s) => s.playerId);
            const secondIds = pair.second.map((s) => s.playerId);
            expect(firstIds.length).toBeGreaterThanOrEqual(5);
            expect(secondIds.length).toBeGreaterThanOrEqual(5);
            expect(totalMinutes(pair.first)).toBeCloseTo(240, 9);
            expect(totalMinutes(pair.second)).toBeCloseTo(240, 9);
            expect(firstIds.some((id) => secondIds.includes(id))).toBe(false);
            for (const slot of [...pair.first, ...pair.second]) {
              expect(slot.minutes).toBeLessThanOrEqual(48);
            }
            sharedTotal += pair.shared.length;
          }
          pairs += 1;
        }
      }

      expect(pairs).toBe(435);
      // Each player on k rosters is shared by k(k-1)/2 pairs, and each pair is asked in both orders:
      // k(k-1) in all. Counted from the same file, so a season with no shared player expects 0.
      const rosterCount = new Map<number, number>();
      for (const team of teams.teams) {
        for (const slot of team.roster) rosterCount.set(slot.playerId, (rosterCount.get(slot.playerId) ?? 0) + 1);
      }
      const expected = [...rosterCount.values()].reduce((sum, k) => sum + k * (k - 1), 0);
      expect(sharedTotal).toBe(expected);
    });
  },
);

describe("pageRosters, the rosters a page shows for its chosen teams", () => {
  const first = team(1, EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
  const second = team(2, EVEN([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]));
  const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [first, second] };
  const players = [player(10, [1, 2])];

  it("pairs two chosen teams, as pairRosters does", () => {
    const page = pageRosters(teams, players, 1, 2);
    expect(page.shared).toEqual([{ playerId: 10, keptBy: 2 }]);
    expect(page.first?.map((s) => s.playerId)).not.toContain(10);
  });

  it("gives a team alone its whole roster, and a team not chosen no roster", () => {
    const page = pageRosters(teams, players, 1, null);
    expect(page.first).toBe(first.roster);
    expect(page.second).toBeNull();
    expect(page.shared).toEqual([]);
  });

  it("does not pair a team with itself", () => {
    const page = pageRosters(teams, players, 1, 1);
    expect(page.first).toBe(first.roster);
    expect(page.second).toBe(first.roster);
    expect(page.shared).toEqual([]);
  });

  it("gives null for a team the export does not have", () => {
    const page = pageRosters(teams, players, 1, 99);
    expect(page.second).toBeNull();
    expect(page.first).toBe(first.roster);
  });
});

describe("dropShared", () => {
  it("removes the shared players this team does not keep, and keeps 240.0", () => {
    const slots = EVEN([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    const shared = [
      { playerId: 3, keptBy: 2 },
      { playerId: 4, keptBy: 1 },
    ];

    const kept = dropShared(slots, shared, 1);

    expect(kept.map((s) => s.playerId)).not.toContain(3);
    expect(kept.map((s) => s.playerId)).toContain(4);
    expect(totalMinutes(kept)).toBeCloseTo(240, 9);
  });
});
