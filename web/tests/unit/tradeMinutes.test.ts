import { describe, expect, it } from "vitest";

import players from "../fixtures/data/players.json";
import teams from "../fixtures/data/teams.json";
import type { PlayersFile, TeamsFile } from "@/lib/data/types";
import type { TradeTeam } from "@/lib/state/tradeMinutes";
import { pageRosters } from "@/lib/state/pairRosters";
import { minutesAfterTrade } from "@/lib/state/tradeMinutes";
import { type KnownIds, type TradeState, decodeTrade } from "@/lib/state/url";

const teamsFile = teams as TeamsFile;
const known: KnownIds = {
  players: new Set((players as PlayersFile).players.map((p) => p.id)),
  eraPlayers: new Set<number>(),
  teams: new Set(teamsFile.teams.map((t) => t.id)),
  seasons: new Set<string>(),
};
const HALVARD = 4;
const NORTHFIELD = 1;

function rosterOf(teamId: number): number[] {
  return teamsFile.teams.find((t) => t.id === teamId)?.roster.map((s) => s.playerId) ?? [];
}

/** The minutes after a trade, with the rosters the page shows for its two teams. */
function afterTrade(t: TradeState, side: TradeTeam) {
  const page = pageRosters(teamsFile, (players as PlayersFile).players, t.a, t.b);
  return minutesAfterTrade({ a: page.first, b: page.second }, t, side);
}

function trade(overrides: Partial<TradeState>): TradeState {
  return { a: HALVARD, b: NORTHFIELD, aOut: [], bOut: [], minutes: [], ...overrides };
}

function totalOf(slots: { minutes: number }[]): number {
  return Math.round(slots.reduce((sum, s) => sum + s.minutes, 0) * 10) / 10;
}

describe("minutesAfterTrade totals", () => {
  const [a0, a1, a2] = rosterOf(HALVARD);
  const [b0] = rosterOf(NORTHFIELD);

  it("keeps 240 minutes for a one-for-one trade on both teams", () => {
    const t = trade({ aOut: [a0 ?? -1], bOut: [b0 ?? -1] });
    expect(totalOf(afterTrade(t, "a"))).toBe(240);
    expect(totalOf(afterTrade(t, "b"))).toBe(240);
  });

  it("keeps 240 minutes when two players go for one", () => {
    const t = trade({ aOut: [a0 ?? -1, a1 ?? -1], bOut: [b0 ?? -1] });
    expect(totalOf(afterTrade(t, "a"))).toBe(240);
    expect(totalOf(afterTrade(t, "b"))).toBe(240);
  });

  it("keeps 240 minutes when three players go for none", () => {
    const t = trade({ aOut: [a0 ?? -1, a1 ?? -1, a2 ?? -1] });
    expect(totalOf(afterTrade(t, "a"))).toBe(240);
  });

  it("puts an incoming player in the outgoing player's place on the team the player joins", () => {
    const t = trade({ aOut: [a0 ?? -1], bOut: [b0 ?? -1] });
    const after = afterTrade(t, "a").map((s) => s.playerId);
    expect(after).toContain(b0);
    expect(after).not.toContain(a0);
  });
});

describe("minutesAfterTrade, which incoming player gets which minutes", () => {
  const [a0] = rosterOf(HALVARD);
  const [b0, b1] = rosterOf(NORTHFIELD);
  const outgoing = teamsFile.teams.find((t) => t.id === HALVARD)?.roster.find((s) => s.playerId === a0)?.minutes;

  function minutesOf(slots: { playerId: number; minutes: number }[], playerId: number | undefined): number | undefined {
    return slots.find((s) => s.playerId === playerId)?.minutes;
  }

  it("gives the first incoming player, in the order they were sent, the minutes the outgoing player left", () => {
    const after = afterTrade(trade({ aOut: [a0 ?? -1], bOut: [b0 ?? -1, b1 ?? -1] }), "a");
    expect(outgoing).toBeGreaterThan(0);
    expect(minutesOf(after, b0)).toBe(Math.round((outgoing ?? NaN) * 10) / 10);
    expect(minutesOf(after, b1)).toBe(0);
  });
});

describe("minutesAfterTrade with hand-set minutes", () => {
  const [a0, a1] = rosterOf(HALVARD);

  it("keeps the order a link gives the settings in", () => {
    const decoded = decodeTrade(`a=${HALVARD}&b=${NORTHFIELD}&m=${a0 ?? -1}:300,${a1 ?? -1}:100`, known);
    expect(decoded.state.minutes.map((s) => s.playerId)).toEqual([a0, a1]);
    expect(decoded.state.minutes.map((s) => s.minutes)).toEqual([30, 10]);
  });

  it("applies two settings one after the other: the later one holds, and the total stays at 240", () => {
    const t = trade({
      minutes: [
        { playerId: a0 ?? -1, minutes: 30 },
        { playerId: a1 ?? -1, minutes: 10 },
      ],
    });
    const slots = afterTrade(t, "a");
    expect(slots.find((s) => s.playerId === a1)?.minutes).toBe(10);
    expect(totalOf(slots)).toBe(240);
  });

  it("applies a later setting to the same player after an earlier one", () => {
    const t = trade({
      minutes: [
        { playerId: a0 ?? -1, minutes: 30 },
        { playerId: a0 ?? -1, minutes: 12 },
      ],
    });
    const slots = afterTrade(t, "a");
    expect(slots.find((s) => s.playerId === a0)?.minutes).toBe(12);
    expect(totalOf(slots)).toBe(240);
  });

  it("keeps a setting for a player who changed side, on the side the player joined", () => {
    const [b0] = rosterOf(NORTHFIELD);
    const t = trade({ aOut: [a0 ?? -1], bOut: [b0 ?? -1], minutes: [{ playerId: a0 ?? -1, minutes: 25 }] });
    const onB = afterTrade(t, "b").find((s) => s.playerId === a0);
    expect(onB?.minutes).toBe(25);
  });
});
