import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import field from "../fixtures/data/field.json";
import teams from "../fixtures/data/teams.json";
import players from "../fixtures/data/players.json";
import type { FieldFile, PlayersFile, Position, Slot, TeamsFile } from "@/lib/data/types";
import { firstVisitTeams } from "@/components/pages/games/firstVisit";
import { BARE_TRADE, addressTrade, openingTrade, opensOnDefaults } from "@/components/pages/games/tradeOpening";
import { fitsWindow } from "@/components/pages/games/boardsFit";
import { orderByPosition } from "@/components/pages/games/lineup";
import { fiveLines, simulatorTestSentence } from "@/components/pages/games/words";
import { tradePickerPlayers } from "@/components/pages/games/tradeState";
import {
  minutesAfterMove,
  simLayout,
  simRule,
} from "@/components/pages/games/simBoard";
import { changeSentence, courtsSentence, pageNames, unratedSentence, zeroMinutesSentence } from "@/components/pages/games/words";
import { homeAwayShares } from "@/components/charts/shares";
import {
  startSim,
  swapSides,
  withPlacement,
  withTeam,
  type SimLoaded,
} from "@/components/pages/games/simState";
import { type KnownIds, type SimState, type TradeState, decodeSim, decodeTrade, encodeSim, encodeTrade } from "@/lib/state/url";
import { tradeRule } from "@/components/pages/games/tradeBoard";
import { totalMinutes } from "@/lib/state/minutes";
import { pairRosters } from "@/lib/state/pairRosters";
import { minutesAfterTrade } from "@/lib/state/tradeMinutes";
import {
  type TradeHistory,
  canUndo,
  chooseTeam,
  clearTrade,
  commitLayout,
  moveMinute,
  resetMinutes,
  settleMinutes,
  startTrade,
  undoTrade,
  type TradeLoaded,
  layoutFor,
  NEEDS_BOTH_TEAMS_TEXT,
  rostersOf,
} from "@/components/pages/games/tradeState";
import { sharedSentence } from "@/components/pages/games/words";

const fieldFile = field as FieldFile;
const teamsFile = teams as TeamsFile;

describe("firstVisitTeams", () => {
  it("takes the two best net ratings of the newest season, the best at home", () => {
    // The fixture's newest season is 2025-26: Halvard (4.88) then Northfield (-0.13).
    const picked = firstVisitTeams(fieldFile, teamsFile);
    const halvard = teamsFile.teams.find((t) => t.abbr === "HAL");
    const northfield = teamsFile.teams.find((t) => t.abbr === "NFK");
    expect(picked).toEqual({ homeId: halvard?.id, awayId: northfield?.id });
  });

  it("only considers teams that are in teams.json", () => {
    const onlyTwo: TeamsFile = { ...teamsFile, teams: teamsFile.teams.filter((t) => t.abbr !== "HAL") };
    const picked = firstVisitTeams(fieldFile, onlyTwo);
    const cold = teamsFile.teams.find((t) => t.abbr === "CRF");
    const northfield = teamsFile.teams.find((t) => t.abbr === "NFK");
    expect(picked).toEqual({ homeId: northfield?.id, awayId: cold?.id });
  });

  it("gives nothing when fewer than two teams are known", () => {
    const one: TeamsFile = { ...teamsFile, teams: teamsFile.teams.slice(0, 1) };
    expect(firstVisitTeams(fieldFile, one)).toBeNull();
  });
});

describe("orderByPosition", () => {
  const player = (id: number, pos: Position | null) => ({ id, pos });

  it("puts a centre near the rim and guards outside", () => {
    const five = orderByPosition([
      player(1, "G"),
      player(2, "C"),
      player(3, "F"),
      player(4, "G-F"),
      player(5, "F"),
    ]);
    // Index 2 is the right block (near the rim); 0, 4 are top and corner; 1, 3 are wings.
    expect(five[2]).toBe(2);
    expect(five[0]).toBe(1);
    expect(five.filter((id) => id !== null)).toHaveLength(5);
  });

  it("gives the one centre the rim spot even when a forward has more minutes", () => {
    // Forwards come first in minutes; the centre still takes the rim, the guards the outside.
    const five = orderByPosition([
      player(1, "F"),
      player(2, "G-F"),
      player(3, "F"),
      player(4, "C"),
      player(5, "G"),
    ]);
    expect(five[2]).toBe(4);
    expect(five[0]).toBe(2);
    expect(five[4]).toBe(5);
  });

  it("gives a player with no position the first free place", () => {
    const five = orderByPosition([player(7, null), player(8, null)]);
    expect(five[0]).toBe(7);
    expect(five[1]).toBe(8);
  });

  it("leaves places empty when there are fewer than five players", () => {
    expect(orderByPosition([player(9, "C")])).toEqual([null, null, 9, null, null]);
  });
});

describe("simLayout", () => {
  const slots: Slot[] = [
    { playerId: 1, minutes: 30 },
    { playerId: 2, minutes: 34 },
    { playerId: 3, minutes: 36 },
    { playerId: 4, minutes: 10 },
    { playerId: 5, minutes: 40 },
    { playerId: 6, minutes: 20 },
    { playerId: 7, minutes: 30 },
  ];
  const positions = new Map<number, Position | null>([
    [1, "G"],
    [2, "F"],
    [3, "C"],
    [4, "G"],
    [5, "F"],
    [6, "C"],
    [7, "G"],
  ]);

  it("puts the five with the most minutes on the floor and the rest on the bench", () => {
    const layout = simLayout(slots, positions);
    expect(layout.floor.filter((id) => id !== null).sort()).toEqual([2, 3, 5, 1, 7].sort());
    expect(layout.bench).toEqual([6, 4]);
  });
});

describe("simRule", () => {
  it("refuses a move from one team to the other", () => {
    const move = {
      playerId: 1,
      from: { zone: "home-floor", index: 0 },
      to: { zone: "away-bench", index: 0 },
    };
    expect(simRule(move)).toBe("Trades are made in the Trade lab.");
  });

  it("allows a bench player to come onto the floor and a starter to go to the bench", () => {
    const toFloor = {
      playerId: 4,
      from: { zone: "home-bench", index: 0 },
      to: { zone: "home-floor", index: 2 },
    };
    const toBench = {
      playerId: 1,
      from: { zone: "home-floor", index: 0 },
      to: { zone: "home-bench", index: 0 },
    };
    expect(simRule(toFloor)).toBeNull();
    expect(simRule(toBench)).toBeNull();
  });
});

describe("minutesAfterMove", () => {
  const slots: Slot[] = [
    { playerId: 1, minutes: 36 },
    { playerId: 2, minutes: 32 },
    { playerId: 3, minutes: 30 },
    { playerId: 4, minutes: 28 },
    { playerId: 5, minutes: 26 },
    { playerId: 6, minutes: 20 },
    { playerId: 7, minutes: 12 },
  ];

  it("swaps the minutes of a bench and a floor player who change places", () => {
    const before = { "home-floor": [1, 2, 3, 4, 5], "home-bench": [6, 7] };
    const after = { "home-floor": [6, 2, 3, 4, 5], "home-bench": [1, 7] };
    const next = minutesAfterMove(before, after, slots, "home");
    expect(next.find((s) => s.playerId === 6)?.minutes).toBe(36);
    expect(next.find((s) => s.playerId === 1)?.minutes).toBe(20);
    expect(next.find((s) => s.playerId === 2)?.minutes).toBe(32);
  });

  it("changes no minutes when a starter moves to an empty place", () => {
    const before = { "home-floor": [1, 2, 3, 4, 5], "home-bench": [6, 7] };
    const after = { "home-floor": [null, 2, 3, 4, 5], "home-bench": [6, 7, 1] };
    expect(minutesAfterMove(before, after, slots, "home")).toEqual(slots);
  });
});

describe("team names on a page", () => {
  const clippers = { city: "LA", name: "Clippers" };
  const lakers = { city: "Los Angeles", name: "Lakers" };
  const halvard = { city: "Halvard", name: "Tides" };

  it("uses the place alone when the two teams have different places", () => {
    expect(pageNames(halvard, { city: "Northfield", name: "Kestrels" })).toEqual(["Halvard", "Northfield"]);
  });

  it("uses the two Los Angeles teams' own names, which already differ", () => {
    expect(pageNames(clippers, lakers)).toEqual(["LA Clippers", "LA Lakers"]);
    expect(pageNames({ city: "Los Angeles", name: "Clippers" }, { city: "LA", name: "Lakers" })).toEqual([
      "LA Clippers",
      "LA Lakers",
    ]);
  });

  it("uses place and name when both teams would show the same place", () => {
    expect(pageNames({ city: "Halvard", name: "Tides" }, { city: "Halvard", name: "Kestrels" })).toEqual([
      "Halvard Tides",
      "Halvard Kestrels",
    ]);
  });

  it("gives an empty name for a team not yet chosen, and the place of the one chosen", () => {
    expect(pageNames(clippers, null)).toEqual(["LA Clippers", ""]);
  });
});

describe("wording", () => {
  it("says better or worse in words, with a likely range", () => {
    expect(changeSentence({ point: 1.8, lo: -2, hi: 5.6 })).toBe(
      "Better by 1.8, likely between 2.0 worse and 5.6 better.",
    );
  });

  it("says a change is worse with a minus sign only in words", () => {
    expect(changeSentence({ point: -0.4, lo: -1.2, hi: 0.4 })).toBe(
      "Worse by 0.4, likely between 1.2 worse and 0.4 better.",
    );
  });

  it("names up to five players with no rating, then how many more", () => {
    expect(unratedSentence([])).toBeNull();
    expect(unratedSentence(["A", "B"])).toBe("No rating, counted as 0: A and B.");
    expect(unratedSentence(["A", "B", "C", "D", "E", "F", "G"])).toBe(
      "No rating, counted as 0: A, B, C, D, E and 2 more.",
    );
  });

  it("ends with one full stop when the last name ends with its own", () => {
    expect(unratedSentence(["Ron Holland", "Gary Payton Jr."])).toBe(
      "No rating, counted as 0: Ron Holland and Gary Payton Jr.",
    );
  });

  it("says which incoming players have 0 minutes, one name or several", () => {
    expect(zeroMinutesSentence([])).toBeNull();
    expect(zeroMinutesSentence(["Alperen Sengun"])).toBe(
      "Alperen Sengun has 0 minutes here. Set them with Change minutes.",
    );
    expect(zeroMinutesSentence(["A", "B"])).toBe("A and B have 0 minutes here. Set them with Change minutes.");
  });
});

const loaded: SimLoaded = { teams: teamsFile, players: players as PlayersFile };
const halvard = teamsFile.teams.find((t) => t.abbr === "HAL")?.id ?? -1;
const northfield = teamsFile.teams.find((t) => t.abbr === "NFK")?.id ?? -1;
const blank: SimState = { home: { team: null, season: null, slots: [] }, away: { team: null, season: null, slots: [] }, seed: 42 };

describe("startSim", () => {
  it("starts on the first-visit teams with their rosters and does not play yet", () => {
    const start = startSim(blank, loaded, { homeId: halvard, awayId: northfield });
    expect(start.page.state.home.team).toBe(halvard);
    expect(start.page.state.away.team).toBe(northfield);
    expect(start.page.state.home.slots).toHaveLength(11);
    expect(start.page.placement["home-floor"]).toHaveLength(5);
    expect(start.played).toBeNull();
  });

  it("plays at once when a shared link names both teams", () => {
    const linked: SimState = {
      home: { team: halvard, season: null, slots: [] },
      away: { team: northfield, season: null, slots: [] },
      seed: 7,
    };
    const start = startSim(linked, loaded, null);
    expect(start.played?.seed).toBe(7);
    expect(start.played?.home.team).toBe(halvard);
  });

  describe("links that would put a team on both sides", () => {
    const first = { homeId: halvard, awayId: northfield };
    const knownIds: KnownIds = {
      players: new Set((players as PlayersFile).players.map((p) => p.id)),
      eraPlayers: new Set<number>(),
      teams: new Set(teamsFile.teams.map((t) => t.id)),
      seasons: new Set<string>(),
    };
    const open = (text: string) => {
      const decoded = decodeSim(text, knownIds);
      return { decoded, start: startSim(decoded.state, loaded, first) };
    };

    it("a=4 takes the other default at home, so Halvard is only away and nothing plays", () => {
      const { start } = open("a=4");
      expect(start.page.state.home.team).toBe(northfield);
      expect(start.page.state.away.team).toBe(halvard);
      expect(start.played).toBeNull();
      expect(start.dropped).toEqual([]);
    });

    it("h=1 takes the other default away, so the two sides differ and nothing plays", () => {
      const { start } = open("h=1");
      expect(start.page.state.home.team).toBe(northfield);
      expect(start.page.state.away.team).toBe(halvard);
      expect(start.played).toBeNull();
    });

    it("h=1&a=999 keeps the valid home team, and the unknown away team is left out", () => {
      const { decoded, start } = open("h=1&a=999");
      expect(decoded.dropped.length).toBeGreaterThan(0);
      expect(start.page.state.home.team).toBe(northfield);
      expect(start.page.state.away.team).toBe(halvard);
      expect(start.played).toBeNull();
    });

    it("h=4&a=4 keeps home, drops away with a note, and does not play", () => {
      const { start } = open("h=4&a=4");
      expect(start.page.state.home.team).toBe(halvard);
      expect(start.page.state.away.team).toBe(northfield);
      expect(start.played).toBeNull();
      expect(start.dropped).toHaveLength(1);
      expect(start.dropped[0]?.text).toContain("both sides");
    });
  });
});

describe("withPlacement", () => {
  it("swaps the minutes when a bench player takes a starter's place", () => {
    const start = startSim(blank, loaded, { homeId: halvard, awayId: northfield });
    const page = start.page;
    const floor = page.placement["home-floor"] ?? [];
    const bench = page.placement["home-bench"] ?? [];
    const starter = floor[0];
    const benchman = bench[0];
    if (starter === null || starter === undefined || benchman === null || benchman === undefined) {
      throw new Error("no players");
    }
    const next = { ...page.placement, "home-floor": [benchman, ...floor.slice(1)], "home-bench": [starter, ...bench.slice(1)] };
    const after = withPlacement(page, next);
    const minutesOf = (id: number) => after.state.home.slots.find((s) => s.playerId === id)?.minutes;
    const before = (id: number) => page.state.home.slots.find((s) => s.playerId === id)?.minutes;
    expect(minutesOf(benchman)).toBe(before(starter));
    expect(minutesOf(starter)).toBe(before(benchman));
  });
});

describe("withTeam and swapSides", () => {
  it("gives a newly chosen team its roster", () => {
    const start = startSim(blank, loaded, { homeId: halvard, awayId: northfield });
    const page = withTeam(start.page, "away", halvard, loaded);
    expect(page.state.away.team).toBe(halvard);
    expect(page.state.away.slots).toHaveLength(11);
  });

  it("does not leave a player on both sides when a link held another team's player at home", () => {
    // A hand-made link puts a Northfield player at home, next to Halvard. Choosing Northfield as
    // away must lay the home side out again from Halvard's roster, so nobody stands on both sides.
    const cold = teamsFile.teams.find((t) => t.abbr === "CRF")?.id ?? -1;
    const halvardIds = new Set(teamsFile.teams.find((t) => t.id === halvard)?.roster.map((r) => r.playerId));
    const northfieldOnly = teamsFile.teams
      .find((t) => t.id === northfield)
      ?.roster.map((r) => r.playerId)
      .find((id) => !halvardIds.has(id));
    expect(northfieldOnly).toBeDefined();
    const knownIds: KnownIds = {
      players: new Set((players as PlayersFile).players.map((p) => p.id)),
      eraPlayers: new Set<number>(),
      teams: new Set(teamsFile.teams.map((t) => t.id)),
      seasons: new Set<string>(),
    };
    const decoded = decodeSim(`h=${halvard}&hs=${northfieldOnly}:24`, knownIds);
    const start = startSim(decoded.state, loaded, { homeId: halvard, awayId: cold });
    const page = withTeam(start.page, "away", northfield, loaded);
    const homeIds = page.state.home.slots.map((s) => s.playerId);
    const awayIds = page.state.away.slots.map((s) => s.playerId);
    expect(page.state.away.team).toBe(northfield);
    expect(awayIds.filter((id) => homeIds.includes(id))).toEqual([]);
    expect(homeIds).not.toContain(northfieldOnly);
    expect(page.state.home.slots).toHaveLength(11);
  });

  it("swaps home and away, teams and placement together", () => {
    const start = startSim(blank, loaded, { homeId: halvard, awayId: northfield });
    const page = swapSides(start.page);
    expect(page.state.home.team).toBe(northfield);
    expect(page.state.away.team).toBe(halvard);
    expect(page.placement["away-floor"]).toEqual(start.page.placement["home-floor"]);
  });
});

const tradeLoaded: TradeLoaded = { teams: teamsFile, players: players as PlayersFile };
const move = (playerId: number, from: string, to: string) => ({
  playerId,
  from: { zone: from, index: 0 },
  to: { zone: to, index: 0 },
});
/** One whole change of a slider: moved to these minutes and let go. */
const setByHand = (history: TradeHistory, playerId: number, minutes: number): TradeHistory =>
  settleMinutes(moveMinute(history, playerId, minutes, tradeLoaded));
const blankTrade: TradeState = { a: null, b: null, aOut: [], bOut: [], minutes: [] };

describe("tradeRule", () => {
  it("sends a player of one team only to the other team's lane tray", () => {
    expect(tradeRule(move(1, "a-floor", "to-b"), null)).toBeNull();
    expect(tradeRule(move(1, "a-floor", "to-a"), null)).not.toBeNull();
    expect(tradeRule(move(1, "a-floor", "a-floor"), null)).not.toBeNull();
    expect(tradeRule(move(2, "b-bench", "to-a"), null)).toBeNull();
    expect(tradeRule(move(2, "b-bench", "to-b"), null)).not.toBeNull();
  });

  it("brings a lane player back home, to the bench or an empty place only", () => {
    expect(tradeRule(move(1, "to-b", "a-bench"), null)).toBeNull();
    expect(tradeRule(move(1, "to-b", "a-floor"), null)).toBeNull();
    expect(tradeRule(move(1, "to-b", "a-floor"), 9)).not.toBeNull();
    expect(tradeRule(move(1, "to-b", "b-bench"), null)).not.toBeNull();
    expect(tradeRule(move(3, "to-a", "b-floor"), null)).toBeNull();
    expect(tradeRule(move(3, "to-a", "a-bench"), null)).not.toBeNull();
  });
});

describe("trade history", () => {
  it("starts with nobody chosen and a layout with no players", () => {
    const h = startTrade(blankTrade, tradeLoaded).history;
    expect(h.now.trade.a).toBeNull();
    expect(h.now.layout["a-floor"]).toEqual([null, null, null, null, null]);
  });

  it("choosing both teams gives each a roster on its board", () => {
    const h1 = chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded);
    const h2 = chooseTeam(h1, "b", 1, tradeLoaded);
    expect(h2.now.trade.b).toBe(1);
    expect(h2.now.layout["b-floor"]?.filter((id) => id !== null)).toHaveLength(5);
    expect(h2.now.layout["b-bench"]).toHaveLength(6);
  });

  it("a move to the lane sends the player, and undo brings the state back", () => {
    const h1 = chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded);
    const h2 = chooseTeam(h1, "b", 1, tradeLoaded);
    const first = h2.now.layout["a-floor"]?.[0];
    if (first === null || first === undefined) throw new Error("no starter");
    const next = {
      ...h2.now.layout,
      "a-floor": [null, ...(h2.now.layout["a-floor"] ?? []).slice(1)],
      "to-b": [first],
    };
    const h3 = commitLayout(h2, next, tradeLoaded);
    expect(h3.now.trade.aOut).toEqual([first]);
    expect(undoTrade(h3).now.trade.aOut).toEqual([]);
  });

  it("clear trade empties the lane and the minutes, keeping the teams", () => {
    const h1 = chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded);
    const h2 = chooseTeam(h1, "b", 1, tradeLoaded);
    const cleared = clearTrade(setByHand(h2, 5, 30), tradeLoaded);
    expect(cleared.now.trade.minutes).toEqual([]);
    expect(cleared.now.trade.a).toBe(4);
  });
});

describe("one undo step per slider drag", () => {
  it("a drag that ends on the value it started with adds no undo step", () => {
    const h1 = chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded);
    const start = chooseTeam(h1, "b", 1, tradeLoaded);
    const starter = start.now.layout["a-floor"]?.[0];
    if (starter === null || starter === undefined) throw new Error("no starter");
    const startedAt = minutesAfterTrade(rostersOf(tradeLoaded, start.now.trade), start.now.trade, "a").find((s) => s.playerId === starter);
    if (startedAt === undefined) throw new Error("starter has no minutes");
    const away = moveMinute(start, starter, startedAt.minutes - 4, tradeLoaded);
    const done = settleMinutes(moveMinute(away, starter, startedAt.minutes, tradeLoaded));
    expect(done).toEqual(start);
    expect(canUndo(done)).toBe(canUndo(start));
  });

  it("a drag that moves through many ticks is one step back, not one per tick", () => {
    const h1 = chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded);
    const h2 = chooseTeam(h1, "b", 1, tradeLoaded);
    const start = h2;
    let during = moveMinute(start, 5, 20, tradeLoaded);
    during = moveMinute(during, 5, 25, tradeLoaded);
    during = moveMinute(during, 5, 31.5, tradeLoaded);
    const done = settleMinutes(during);
    expect(done.now.trade.minutes).toEqual([{ playerId: 5, minutes: 31.5 }]);
    expect(done.past).toHaveLength(start.past.length + 1);
    expect(undoTrade(done).now.trade.minutes).toEqual(start.now.trade.minutes);
    // While the drag goes on the page shows the same view, with no extra history.
    expect(during.now).toEqual(done.now);
    expect(during.past).toEqual(start.past);
  });
});

describe("a slider that moves with no drag end", () => {
  const ready = chooseTeam(chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded), "b", 1, tradeLoaded);
  const [first = -1, second = -1, sent = -1] = ready.now.layout["a-floor"]?.filter((id) => id !== null) ?? [];

  /** The minutes a history shows for both teams; every team is at 240.0 in every state. */
  function shown(history: TradeHistory): Slot[][] {
    return (["a", "b"] as const).map((side) => {
      const slots = minutesAfterTrade(rostersOf(tradeLoaded, history.now.trade), history.now.trade, side);
      expect(totalMinutes(slots)).toBe(240);
      return slots;
    });
  }

  function send(history: TradeHistory, playerId: number): TradeHistory {
    const floor = history.now.layout["a-floor"] ?? [];
    return commitLayout(
      history,
      { ...history.now.layout, "a-floor": floor.map((id) => (id === playerId ? null : id)), "to-b": [playerId] },
      tradeLoaded,
    );
  }

  it("can be undone at once, and Undo gives back the state before it", () => {
    const opened = startTrade({ ...blankTrade, a: 4, b: 1 }, tradeLoaded).history;
    expect(canUndo(opened)).toBe(false);
    const moved = moveMinute(opened, first, 20, tradeLoaded);
    expect(canUndo(moved)).toBe(true);
    expect(undoTrade(moved)).toEqual(opened);
  });

  it("is a step of its own when another slider moves", () => {
    const one = moveMinute(moveMinute(ready, first, 20, tradeLoaded), first, 22, tradeLoaded);
    const two = moveMinute(one, second, 10, tradeLoaded);
    expect(two.now.trade.minutes).toEqual([
      { playerId: first, minutes: 22 },
      { playerId: second, minutes: 10 },
    ]);
    shown(two);
    expect(shown(undoTrade(two))).toEqual(shown(one));
    expect(undoTrade(undoTrade(two))).toEqual(ready);
  });

  it("stays in order when a player is sent in between", () => {
    const one = moveMinute(ready, first, 20, tradeLoaded);
    const two = send(one, sent);
    const three = moveMinute(two, second, 10, tradeLoaded);
    shown(three);
    expect(undoTrade(three)).toEqual(two);
    expect(shown(undoTrade(two))).toEqual(shown(one));
    expect(undoTrade(two).now.trade.aOut).toEqual([]);
    expect(undoTrade(undoTrade(two))).toEqual(ready);
  });

  it("is kept as a step by clear, reset and a change of team", () => {
    const one = moveMinute(ready, first, 20, tradeLoaded);
    for (const next of [clearTrade(one, tradeLoaded), resetMinutes(one), chooseTeam(one, "b", 2, tradeLoaded)]) {
      expect(next.now.trade.minutes).toEqual([]);
      expect(undoTrade(next).now).toEqual(one.now);
      expect(undoTrade(undoTrade(next))).toEqual(ready);
    }
  });
});

describe("fitsWindow", () => {
  it("says the boards may stick when they and their top gap fit the window", () => {
    expect(fitsWindow(700, 800, 16)).toBe(true);
    expect(fitsWindow(784, 800, 16)).toBe(true);
  });

  it("says they may not stick when they are taller than the window", () => {
    expect(fitsWindow(785, 800, 16)).toBe(false);
  });
});

describe("startTrade and the links it is given", () => {
  it("says the link's players were left out once when only one team is known", () => {
    const halvardPlayer = teamsFile.teams.find((t) => t.id === 4)?.roster[0]?.playerId ?? -1;
    const northfieldPlayer = teamsFile.teams.find((t) => t.id === 1)?.roster[0]?.playerId ?? -1;
    const start = startTrade(
      { a: 4, b: 999, aOut: [halvardPlayer], bOut: [northfieldPlayer], minutes: [] },
      tradeLoaded,
    );
    const left = start.dropped.filter((d) => d.text.startsWith("Players can be sent once both teams"));
    expect(left).toHaveLength(1);
  });

  const knownIds: KnownIds = {
    players: new Set((players as PlayersFile).players.map((p) => p.id)),
    eraPlayers: new Set<number>(),
    teams: new Set(teamsFile.teams.map((t) => t.id)),
    seasons: new Set<string>(),
  };
  const rosterOf = (teamId: number): number[] =>
    teamsFile.teams.find((t) => t.id === teamId)?.roster.map((s) => s.playerId) ?? [];
  const open = (text: string) => {
    const decoded = decodeTrade(text, knownIds);
    const start = startTrade(decoded.state, tradeLoaded);
    return { history: start.history, dropped: [...decoded.dropped, ...start.dropped] };
  };

  it("a=4&b=1&ao=101 leaves out a player who is not on the Halvard team, and says so in a sentence", () => {
    const start = open("a=4&b=1&ao=101");
    expect(start.history.now.trade.aOut).toEqual([]);
    expect(start.dropped.map((d) => d.text)).toContain(
      "Dario Velasquez is not on the Halvard team, so that part of the link was left out.",
    );
  });

  it("a=4&b=1&ao=112 keeps Keanu Abara only when Keanu Abara is on Halvard", () => {
    const start = open("a=4&b=1&ao=112");
    const onHalvard = rosterOf(4).includes(112);
    expect(start.history.now.trade.aOut).toEqual(onHalvard ? [112] : []);
    expect(start.dropped.length).toBe(onHalvard ? 0 : 1);
  });

  it("a=4&b=4 keeps team a, drops team b, and sends nobody from it", () => {
    const start = open("a=4&b=4");
    expect(start.history.now.trade.a).toBe(4);
    expect(start.history.now.trade.b).toBeNull();
    expect(start.history.now.trade.bOut).toEqual([]);
    expect(start.dropped.length).toBeGreaterThan(0);
  });

  it("a=4&ao=133 with one team sends nobody and says that both teams are needed", () => {
    const start = open("a=4&ao=133");
    expect(start.history.now.trade.aOut).toEqual([]);
    expect(start.dropped.map((d) => d.text).join(" ")).toContain("once both teams are chosen");
  });
});

describe("a hand-set minute is removed when its player changes side", () => {
  /** Team a is 4 and team b is 1; the first starter of team a, with the minutes the engine gives that player at home. */
  function withStarter() {
    const h2 = chooseTeam(chooseTeam(startTrade(blankTrade, tradeLoaded).history, "a", 4, tradeLoaded), "b", 1, tradeLoaded);
    const first = h2.now.layout["a-floor"]?.[0];
    if (first === null || first === undefined) throw new Error("no starter");
    const untouched = minutesAfterTrade(rostersOf(tradeLoaded, h2.now.trade), h2.now.trade, "a").find((s) => s.playerId === first);
    if (untouched === undefined) throw new Error("starter not on the roster");
    return { h2, first, rosterMinutes: untouched.minutes };
  }

  /** Sends a player from team a's floor into the lane for team b. */
  function sendOut(h: ReturnType<typeof chooseTeam>, playerId: number) {
    const floor = h.now.layout["a-floor"] ?? [];
    return commitLayout(
      h,
      { ...h.now.layout, "a-floor": floor.map((id) => (id === playerId ? null : id)), "to-b": [playerId] },
      tradeLoaded,
    );
  }

  /** Brings a lane player back to an empty place on team a's floor. */
  function bringBack(h: ReturnType<typeof chooseTeam>, playerId: number) {
    const floor = h.now.layout["a-floor"] ?? [];
    const empty = floor.indexOf(null);
    const next = [...floor];
    next[empty] = playerId;
    return commitLayout(h, { ...h.now.layout, "a-floor": next, "to-b": [] }, tradeLoaded);
  }

  it("removes the setting when the player is sent to the other team", () => {
    const { h2, first } = withStarter();
    const sent = sendOut(setByHand(h2, first, 30), first);
    expect(sent.now.trade.minutes.some((s) => s.playerId === first)).toBe(false);
  });

  it("a player sent out, set to 5 on the other team, then brought back plays the engine minutes at home", () => {
    const { h2, first, rosterMinutes } = withStarter();
    const away = setByHand(sendOut(setByHand(h2, first, 30), first), first, 5);
    expect(away.now.trade.minutes.some((s) => s.playerId === first && s.minutes === 5)).toBe(true);
    const home = bringBack(away, first);
    expect(home.now.trade.minutes.some((s) => s.playerId === first)).toBe(false);
    expect(minutesAfterTrade(rostersOf(tradeLoaded, home.now.trade), home.now.trade, "a").find((s) => s.playerId === first)?.minutes).toBe(
      rosterMinutes,
    );
  });

  it("keeps the setting of another player who did not change side", () => {
    const { h2, first } = withStarter();
    const second = h2.now.layout["a-floor"]?.[1];
    if (second === null || second === undefined) throw new Error("no second starter");
    const timed = setByHand(h2, second, 12);
    const back = bringBack(sendOut(setByHand(timed, first, 30), first), first);
    expect(back.now.trade.minutes).toEqual([{ playerId: second, minutes: 12 }]);
  });

  it("undo brings the removed setting back", () => {
    const { h2, first } = withStarter();
    const timed = setByHand(h2, first, 30);
    const sent = sendOut(timed, first);
    expect(undoTrade(sent).now.trade.minutes).toEqual([{ playerId: first, minutes: 30 }]);
  });
});

describe("change sentences", () => {
  it("says No change only when the point and both ends are level", () => {
    expect(changeSentence({ point: 0, lo: 0, hi: 0 })).toBe("No change.");
  });

  it("says No clear change when the point is level but the range is not", () => {
    expect(changeSentence({ point: 0, lo: -5, hi: 5 })).toBe(
      "No clear change, likely between 5.0 worse and 5.0 better.",
    );
  });

  it("never shows a minus for a change that rounds to 0.0", () => {
    expect(changeSentence({ point: -0.04, lo: -0.04, hi: 3 })).not.toContain("-");
    expect(changeSentence({ point: -0.04, lo: -0.04, hi: 3 })).toContain("No clear change");
  });

  it("says Better exactly when the after net is above the before net, and Worse otherwise", () => {
    const sentenceFor = (before: number, after: number) =>
      changeSentence({ point: after - before, lo: after - before - 1, hi: after - before + 1 });
    expect(sentenceFor(1, 3).startsWith("Better")).toBe(true);
    expect(sentenceFor(3, 1).startsWith("Worse")).toBe(true);
  });
});

describe("win shares on the simulator", () => {
  it("never adds up to more or less than 100 for a share of 50.5%", () => {
    const shares = homeAwayShares(0.505);
    expect(shares).toEqual({ home: "51%", away: "49%" });
  });
});


/** The first player of Halvard (4), who played for Northfield (1) last and so counts for Northfield. */
const halvardTeam = teamsFile.teams.find((t) => t.id === 4);
const shared = halvardTeam?.roster[0]?.playerId ?? -1;
const sharedTeams: TeamsFile = {
  ...teamsFile,
  teams: teamsFile.teams.map((t) =>
    t.id === 1 ? { ...t, roster: [...t.roster, { playerId: shared, minutes: 10 }] } : t,
  ),
};
const sharedPlayers: PlayersFile = {
  ...(players as PlayersFile),
  players: (players as PlayersFile).players.map((p) => (p.id === shared ? { ...p, teams: [4, 1] } : p)),
};
const sharedLoaded: TradeLoaded = { teams: sharedTeams, players: sharedPlayers };
const name = sharedPlayers.players.find((p) => p.id === shared)?.name ?? "";

describe("a player on both teams of a trade", () => {

  it("stands the player with the later team only, and says so when a link sends the player", () => {
    const start = startTrade({ ...blankTrade, a: 4, b: 1, aOut: [shared] }, sharedLoaded);
    expect(start.history.now.trade.aOut).not.toContain(shared);
    expect(start.dropped.map((d) => d.text)).toContain(
      `${name} now counts for Northfield, so that part of the link was left out.`,
    );
  });

  it("never puts the player in two lanes of the boards", () => {
    const layout = layoutFor({ ...blankTrade, a: 4, b: 1 }, sharedLoaded);
    const zonesWithPlayer = Object.entries(layout)
      .filter(([, list]) => list.includes(shared))
      .map(([zone]) => zone);
    expect(zonesWithPlayer).toHaveLength(1);
    expect(zonesWithPlayer[0]?.startsWith("b-")).toBe(true);
  });

  it("keeps 240.0 on the team the player leaves", () => {
    const view = chooseTeam(chooseTeam(startTrade(blankTrade, sharedLoaded).history, "a", 4, sharedLoaded), "b", 1, sharedLoaded);
    const after = minutesAfterTrade(rostersOf(sharedLoaded, view.now.trade), view.now.trade, "a");
    expect(after.map((s) => s.playerId)).not.toContain(shared);
    expect(Math.round(after.reduce((sum, s) => sum + s.minutes, 0) * 10) / 10).toBe(240);
  });
});

describe("the shared-player line", () => {
  const names = new Map([
    [1, "Trae Young"],
    [2, "A"],
    [3, "B"],
    [4, "C"],
  ]);
  const nameOf = (id: number): string => names.get(id) ?? `Player ${id}`;
  const labelOf = (id: number): string => (id === 1 ? "Washington" : "Utah");

  it("names the one player and the team that counts the player", () => {
    expect(sharedSentence([{ playerId: 1, keptBy: 1 }], "2025-26", nameOf, labelOf)).toBe(
      "Trae Young played for both teams in 2025-26 and counts for Washington here, the later one.",
    );
  });

  it("counts several players and groups them by the team that keeps them", () => {
    const four = [
      { playerId: 2, keptBy: 2 },
      { playerId: 3, keptBy: 2 },
      { playerId: 1, keptBy: 1 },
      { playerId: 4, keptBy: 2 },
    ];
    expect(sharedSentence(four, "2025-26", nameOf, labelOf)).toBe(
      "4 players played for both teams in 2025-26. Each counts only for the later one: Utah has A, B and C; Washington has Trae Young.",
    );
  });

  it("ends with one full stop when the last name ends with its own", () => {
    const juniors = (id: number): string => (id === 2 ? "Tim Hardaway Jr." : nameOf(id));
    const pair = [
      { playerId: 3, keptBy: 2 },
      { playerId: 2, keptBy: 2 },
    ];
    expect(sharedSentence(pair, "2025-26", juniors, labelOf)).toBe(
      "2 players played for both teams in 2025-26. Each counts only for the later one: Utah has B and Tim Hardaway Jr.",
    );
  });

  it("says nothing when no player is shared", () => {
    expect(sharedSentence([], "2025-26", nameOf, labelOf)).toBeNull();
  });
});

describe("a player on both teams of the simulator", () => {
  const otherTeam = teamsFile.teams.find((t) => t.id !== 1 && t.id !== 4)?.id ?? -1;
  const rosterIds = (slots: readonly Slot[]): number[] => slots.map((s) => s.playerId);

  it("gives the player to the later team only, and leaves the earlier team's roster without the player", () => {
    const start = startSim({ ...blank, home: { team: 4, season: null, slots: [] }, away: { team: 1, season: null, slots: [] } }, sharedLoaded, null);
    expect(rosterIds(start.page.state.home.slots)).not.toContain(shared);
    expect(rosterIds(start.page.state.away.slots)).toContain(shared);
  });

  it("drops a link's shared player from the earlier team and says which team counts the player", () => {
    const linkedHome: Slot[] = [{ playerId: shared, minutes: 12 }, ...(teamsFile.teams.find((t) => t.id === 4)?.roster ?? []).slice(1)];
    const start = startSim({ ...blank, home: { team: 4, season: null, slots: linkedHome }, away: { team: 1, season: null, slots: [{ playerId: shared, minutes: 12 }] } }, sharedLoaded, null);
    expect(rosterIds(start.page.state.home.slots)).not.toContain(shared);
    expect(start.dropped.map((d) => d.text)).toContain(`${name} now counts for Northfield, so that part of the link was left out.`);
    expect(Math.round(start.page.state.home.slots.reduce((sum, s) => sum + s.minutes, 0) * 10) / 10).toBe(240);
  });

  it("gives the player back to the earlier team when a change of team ends the sharing", () => {
    const start = startSim({ ...blank, home: { team: 4, season: null, slots: [] }, away: { team: 1, season: null, slots: [] } }, sharedLoaded, null);
    const page = withTeam(start.page, "away", otherTeam, sharedLoaded);
    expect(rosterIds(page.state.home.slots)).toContain(shared);
    expect(page.placement["home-bench"]?.includes(shared) || page.placement["home-floor"]?.includes(shared)).toBe(true);
  });

  it("keeps the player with the later team when the sides are swapped", () => {
    const start = startSim({ ...blank, home: { team: 4, season: null, slots: [] }, away: { team: 1, season: null, slots: [] } }, sharedLoaded, null);
    const swapped = swapSides(start.page);
    expect(rosterIds(swapped.state.home.slots)).toContain(shared);
    expect(rosterIds(swapped.state.away.slots)).not.toContain(shared);
  });
});

describe("a simulator link that lists one player on both sides", () => {
  const PLACED = "A player is already placed, so this place was left out.";
  const idsOf = (slots: readonly Slot[]): number[] => slots.map((s) => s.playerId);
  const knownOf = (files: SimLoaded): KnownIds => ({
    players: new Set(files.players.players.map((p) => p.id)),
    eraPlayers: new Set<number>(),
    teams: new Set(files.teams.teams.map((t) => t.id)),
    seasons: new Set<string>(),
  });
  const rosterIn = (files: SimLoaded, teamId: number): Slot[] =>
    (files.teams.teams.find((t) => t.id === teamId)?.roster ?? []).map((s) => ({ ...s }));

  /** Opens the link of these two sides as the page does, through its text. */
  function open(files: SimLoaded, home: SimState["home"], away: SimState["away"]) {
    const decoded = decodeSim(encodeSim({ home, away, seed: 42 }), knownOf(files));
    const start = startSim(decoded.state, files, null);
    return {
      home: start.page.state.home.slots,
      away: start.page.state.away.slots,
      played: start.played,
      state: start.page.state,
      dropped: [...decoded.dropped, ...start.dropped],
    };
  }

  /** The fixture's shared player with 10 minutes on Northfield too, and Northfield still at 240. */
  const bothRosters = (teamId: number): Slot[] =>
    teamId === 4
      ? rosterIn(loaded, 4)
      : [...rosterIn(loaded, 1).map((s, i) => (i === 0 ? { ...s, minutes: s.minutes - 10 } : s)), { playerId: shared, minutes: 10 }];

  for (const [home, away] of [
    [4, 1],
    [1, 4],
  ] as const) {
    it(`takes a shared player off the earlier team only, with one sentence, for teams ${home} and ${away}`, () => {
      const start = open(sharedLoaded, { team: home, season: null, slots: bothRosters(home) }, { team: away, season: null, slots: bothRosters(away) });
      const earlier = home === 4 ? start.home : start.away;
      const later = home === 4 ? start.away : start.home;
      expect(idsOf(earlier)).not.toContain(shared);
      expect(later.find((s) => s.playerId === shared)?.minutes).toBe(10);
      expect(start.dropped).toEqual([
        { text: `${name} now counts for Northfield, so that part of the link was left out.`, playerId: null },
      ]);
      expect(totalMinutes(start.home)).toBe(240);
      expect(totalMinutes(start.away)).toBe(240);
      expect(start.played).toEqual(start.state);
    });
  }

  it("takes any other player off the away side, with today's sentence, and keeps both sides at 240.0", () => {
    const home = rosterIn(loaded, 4);
    const visitor = home[2]?.playerId ?? -1;
    const away = rosterIn(loaded, 1).map((s, i) => (i === 3 ? { ...s, playerId: visitor } : s));
    const start = open(loaded, { team: 4, season: null, slots: home }, { team: 1, season: null, slots: away });
    expect(idsOf(start.home)).toEqual(idsOf(home));
    expect(totalMinutes(start.home)).toBe(240);
    expect(idsOf(start.away)).toEqual(idsOf(away).filter((id) => id !== visitor));
    expect(start.dropped).toEqual([{ text: PLACED, playerId: visitor }]);
    expect(totalMinutes(start.away)).toBe(240);
  });

  it("gives the away team its roster when every away player of the link is already at home", () => {
    const home = rosterIn(loaded, 4);
    const start = open(loaded, { team: 4, season: null, slots: home }, { team: 1, season: null, slots: home });
    expect(idsOf(start.home)).toEqual(idsOf(home));
    expect(start.away).toEqual(rosterIn(loaded, 1));
    expect(start.dropped).toEqual([{ text: PLACED, playerId: null }]);
  });

  it("takes a home player of the link off the away team's own roster", () => {
    const visitor = rosterIn(loaded, 1)[0]?.playerId ?? -1;
    const home = rosterIn(loaded, 4).map((s, i) => (i === 0 ? { ...s, playerId: visitor } : s));
    const start = open(loaded, { team: 4, season: null, slots: home }, { team: 1, season: null, slots: [] });
    expect(idsOf(start.home)).toContain(visitor);
    expect(idsOf(start.away)).not.toContain(visitor);
    expect(start.dropped).toEqual([{ text: PLACED, playerId: visitor }]);
    expect(totalMinutes(start.away)).toBe(240);
  });

  const realDir = process.env.SIMNBA_SITE_DATA;
  it.skipIf(realDir === undefined)("holds for all 104 ordered pairs of the real export that share a player", () => {
    const read = <T>(file: string): T => JSON.parse(readFileSync(`${realDir ?? ""}/${file}`, "utf8")) as T;
    const real: SimLoaded = { teams: read<TeamsFile>("teams.json"), players: read<PlayersFile>("players.json") };
    let pairs = 0;
    for (const { id: home } of real.teams.teams) {
      for (const { id: away } of real.teams.teams) {
        if (home === away) continue;
        const expected = pairRosters(real.teams, real.players.players, home, away).shared;
        if (expected.length === 0) continue;
        pairs += 1;
        const start = open(real, { team: home, season: null, slots: rosterIn(real, home) }, { team: away, season: null, slots: rosterIn(real, away) });
        const label = `${home} against ${away}`;
        for (const { playerId, keptBy } of expected) {
          expect(idsOf(start.home).includes(playerId), label).toBe(keptBy === home);
          expect(idsOf(start.away).includes(playerId), label).toBe(keptBy === away);
          const player = real.players.players.find((p) => p.id === playerId)?.name ?? "";
          expect(start.dropped.filter((d) => d.text.startsWith(`${player} now counts for `)), label).toHaveLength(1);
        }
        expect(start.dropped, label).toHaveLength(expected.length);
        expect(totalMinutes(start.home), label).toBe(240);
        expect(totalMinutes(start.away), label).toBe(240);
      }
    }
    expect(pairs).toBe(104);
  });
});

describe("the trade lab opens with the first-visit teams when the address names no team", () => {
  const defaults = firstVisitTeams(fieldFile, teamsFile);
  const tradeKnown: KnownIds = {
    players: new Set(players.players.map((p) => p.id)),
    eraPlayers: new Set(),
    teams: new Set(teamsFile.teams.map((t) => t.id)),
    seasons: new Set(),
  };
  const [first, second] = teamsFile.teams;
  const teamIds = [first?.id ?? -1, second?.id ?? -1];

  it("has first-visit teams to open with", () => {
    expect(defaults).not.toBeNull();
  });

  it("opens with both first-visit teams and nobody traded when the address is bare", () => {
    const opened = openingTrade(decodeTrade("", tradeKnown), "", defaults);
    expect(opened.state.a).toBe(defaults?.homeId);
    expect(opened.state.b).toBe(defaults?.awayId);
    expect(opened.state.aOut).toEqual([]);
    expect(opened.state.bOut).toEqual([]);
  });

  it("leaves an address that names one team as it is", () => {
    const search = `a=${teamIds[0]}`;
    const opened = openingTrade(decodeTrade(search, tradeKnown), search, defaults);
    expect(opened.state.a).toBe(teamIds[0]);
    expect(opened.state.b).toBeNull();
  });

  it("leaves an address that names both teams as it is", () => {
    const search = `a=${teamIds[1]}&b=${teamIds[0]}`;
    const opened = openingTrade(decodeTrade(search, tradeKnown), search, defaults);
    expect(opened.state.a).toBe(teamIds[1]);
    expect(opened.state.b).toBe(teamIds[0]);
  });

  it("opens as today, with its sentence, when the address holds a broken team", () => {
    const search = "a=999999";
    const opened = openingTrade(decodeTrade(search, tradeKnown), search, defaults);
    expect(opened.state.a).toBeNull();
    expect(opened.state.b).toBeNull();
    expect(opened.dropped.length).toBeGreaterThan(0);
  });

  it("drops the players and minutes of a link that names no team, and says so", () => {
    const [sent, other] = players.players;
    const search = encodeTrade({
      a: null,
      b: null,
      aOut: [sent?.id ?? -1],
      bOut: [other?.id ?? -1],
      minutes: [{ playerId: sent?.id ?? -1, minutes: 20 }],
    });
    const opened = openingTrade(decodeTrade(search, tradeKnown), search, defaults);
    expect(opened.state.a).toBe(defaults?.homeId);
    expect(opened.state.b).toBe(defaults?.awayId);
    expect(opened.state.aOut).toEqual([]);
    expect(opened.state.bOut).toEqual([]);
    expect(opened.state.minutes).toEqual([]);
    expect(opened.dropped.map((d) => d.text)).toContain(NEEDS_BOTH_TEAMS_TEXT);
  });

  it("writes a minute set by a keyboard change on a first visit, before the change is settled", () => {
    const opened = openingTrade(decodeTrade("", tradeKnown), "", defaults);
    const start = startTrade(opened.state, tradeLoaded).history;
    expect(addressTrade(start, true)).toEqual(BARE_TRADE);
    const playerId = rostersOf(tradeLoaded, start.now.trade).a?.[0]?.playerId ?? -1;
    const moving = moveMinute(start, playerId, 12, tradeLoaded);
    expect(moving.open).not.toBeNull();
    expect(addressTrade(moving, true).minutes.length).toBeGreaterThan(0);
  });

  it("keeps the address bare until the reader changes something", () => {
    expect(opensOnDefaults("", defaults)).toBe(true);
    expect(opensOnDefaults(`a=${teamIds[0]}`, defaults)).toBe(false);
    expect(opensOnDefaults("a=999999", defaults)).toBe(false);
    expect(opensOnDefaults("", null)).toBe(false);
  });
});

describe("the courts line on the simulator and the trade lab", () => {
  it("says the five who played the most minutes start when a team is chosen, in the data's season", () => {
    expect(courtsSentence("2025-26")).toBe("When you choose a team, the five who played the most minutes in 2025-26 start.");
  });
});

describe("which sides have fives drawn from minutes", () => {
  it("says both at once when both sides are drawn from minutes", () => {
    expect(fiveLines({ name: "Halvard", sampled: true }, { name: "Northfield", sampled: true })).toEqual([
      "Both teams' fives are drawn from their minutes.",
    ]);
  });

  it("gives one line for a side alone, with the possessive right for a name ending in s", () => {
    expect(fiveLines({ name: "Halvard", sampled: true }, { name: "Northfield", sampled: false })).toEqual([
      "Halvard's fives are drawn from its minutes.",
    ]);
    expect(fiveLines({ name: "Halvard", sampled: false }, { name: "LA Lakers", sampled: true })).toEqual([
      "LA Lakers' fives are drawn from its minutes.",
    ]);
  });

  it("says nothing when neither side is drawn from minutes", () => {
    expect(fiveLines({ name: "Halvard", sampled: false }, { name: "Northfield", sampled: false })).toEqual([]);
  });
});

describe("the simulator's test sentence", () => {
  const row = (verdict: "beats" | "ties" | "loses") => ({ pages: ["simulator" as const], verdict });

  it("says it did about as well as two simpler methods when both are ties", () => {
    expect(simulatorTestSentence([row("ties"), row("ties")])).toBe(
      "In tests it did about as well as two simpler methods.",
    );
  });

  it("says it beat two simpler methods when both are beaten", () => {
    expect(simulatorTestSentence([row("beats"), row("beats")])).toBe("In tests it beat two simpler methods.");
  });

  it("says it did worse than two simpler methods when both lose", () => {
    expect(simulatorTestSentence([row("loses"), row("loses")])).toBe(
      "In tests it did worse than two simpler methods.",
    );
  });

  it("names each simpler method's outcome when the two differ, in row order", () => {
    expect(simulatorTestSentence([row("beats"), row("ties")])).toBe(
      "In tests it beat one simpler method and did about as well as the other.",
    );
    expect(simulatorTestSentence([row("beats"), row("loses")])).toBe(
      "In tests it beat one simpler method and did worse than the other.",
    );
    expect(simulatorTestSentence([row("ties"), row("beats")])).toBe(
      "In tests it did about as well as one simpler method and beat the other.",
    );
    expect(simulatorTestSentence([row("ties"), row("loses")])).toBe(
      "In tests it did about as well as one simpler method and did worse than the other.",
    );
    expect(simulatorTestSentence([row("loses"), row("beats")])).toBe(
      "In tests it did worse than one simpler method and beat the other.",
    );
    expect(simulatorTestSentence([row("loses"), row("ties")])).toBe(
      "In tests it did worse than one simpler method and did about as well as the other.",
    );
  });

  it("says nothing when the page has no two rows", () => {
    expect(simulatorTestSentence([])).toBe(null);
    expect(simulatorTestSentence([row("ties")])).toBe(null);
    expect(simulatorTestSentence([{ pages: ["team"], verdict: "ties" }, row("ties")])).toBe(null);
  });
});

describe("the trade lab's player picker", () => {
  it("reads two players of one name differently when one has no position", () => {
    const base = (players as PlayersFile).players[0];
    if (base === undefined) throw new Error("the fixture has no players");
    const withPos = { ...base, id: 900, name: "Tony Mitchell", pos: "F" as const, draw: base.draw };
    const noPos = { ...base, id: 901, name: "Tony Mitchell", pos: null, draw: base.draw };
    const rows = tradePickerPlayers(
      [{ playerId: 900 }, { playerId: 901 }],
      [900, 901],
      [withPos, noPos],
      () => "Tony Mitchell",
    );
    expect(rows.map((r) => r.detail)).toEqual(["F", "no position listed"]);
  });
});
