import { describe, expect, it } from "vitest";

import {
  BENCH,
  FLOOR,
  type RosterState,
  addStep,
  answerPrefix,
  firstVisitPick,
  fiveSentence,
  isRealRoster,
  moveStep,
  placeByPosition,
  realNetSentence,
  removeStep,
  sameRoster,
  setMinutesStep,
  startingPlacement,
  topFive,
  untouched,
  viewOf,
} from "@/components/pages/team/rosterState";
import { asOfWords, dialogHeading, teamNote, teamTitle } from "@/components/pages/team/teamWords";
import { changeWords, checkSwapLink, courtFive, minutesSentence, unratedSentence } from "@/components/pages/team/swapState";
import { playLinkOf, seasonLinkOf, simulatorLinkOf } from "@/components/pages/team/teamLinks";
import type { FieldFile, Position, SeasonTeam, Slot, Team, TeamsFile } from "@/lib/data/types";
import { type KnownIds, type TeamState, decodeSeason, decodeSim } from "@/lib/state/url";

const POS: Record<number, Position | null> = {
  1: "G",
  2: "G",
  3: "F",
  4: "C",
  5: "C-F",
  6: "G-F",
  7: null,
  8: "F",
};
const NAMES: Record<number, string> = {
  1: "Alex Caruso",
  2: "Luguentz Dort",
  3: "Jalen Williams",
  4: "Isaiah Hartenstein",
  5: "Chet Holmgren",
  6: "Cason Wallace",
  7: "Ajay Mitchell",
  8: "Kenrich Williams",
};
const names = (id: number): string => NAMES[id] ?? `Player ${id}`;
const posOf = (id: number): Position | null => POS[id] ?? null;

const SLOTS: Slot[] = [
  { playerId: 1, minutes: 40 },
  { playerId: 2, minutes: 36 },
  { playerId: 3, minutes: 34 },
  { playerId: 4, minutes: 32 },
  { playerId: 5, minutes: 30 },
  { playerId: 6, minutes: 26 },
  { playerId: 7, minutes: 22 },
  { playerId: 8, minutes: 20 },
];

/** The state for a roster; the floor is the top five by minutes unless ids are given. */
function start(slots: Slot[] = SLOTS, floorIds: number[] = []): RosterState {
  return {
    team: 1,
    season: "2025-26",
    slots,
    placement: startingPlacement(slots, posOf, floorIds),
    note: { message: "", deltas: {} },
  };
}

const minutesOf = (state: RosterState, id: number): number =>
  state.slots.find((s) => s.playerId === id)?.minutes ?? -1;
const total = (slots: readonly Slot[]): number => slots.reduce((sum, s) => sum + s.minutes, 0);
const indexIn = (list: readonly (number | null)[] | undefined, id: number): number =>
  list?.indexOf(id) ?? -1;

describe("placing the starting five", () => {
  it("puts the top five by minutes on the floor and the rest on the bench", () => {
    const placed = startingPlacement(SLOTS, posOf, []);
    const onFloor = (placed.floor ?? []).filter((id): id is number => id !== null);
    expect([...onFloor].sort((a, b) => a - b)).toEqual([1, 2, 3, 4, 5]);
    expect(placed.bench).toEqual([6, 7, 8]);
  });

  it("breaks ties in minutes by the team's own order", () => {
    const tied: Slot[] = [1, 2, 3, 4, 5, 6].map((playerId) => ({ playerId, minutes: 20 }));
    expect(topFive(tied)).toEqual([1, 2, 3, 4, 5]);
  });

  it("puts the centre nearest the rim and the guards on the outside places", () => {
    const spots = placeByPosition([
      { id: 1, pos: "G" },
      { id: 4, pos: "C" },
      { id: 3, pos: "F" },
      { id: 2, pos: "G" },
      { id: 6, pos: "G-F" },
    ]);
    // Index 2 is the right block, the only place nearest the rim.
    expect(spots[2]).toBe(4);
    expect(spots[4]).toBe(3);
    expect(spots[3]).toBe(6);
    expect([spots[0], spots[1]].sort()).toEqual([1, 2]);
  });

  it("gives the same places for the same players in the same order", () => {
    const list = [
      { id: 1, pos: "G" as const },
      { id: 4, pos: "C" as const },
    ];
    expect(placeByPosition(list)).toEqual(placeByPosition(list));
  });
});

describe("moves on the board", () => {
  it("swaps minutes when a bench player and a floor player change places", () => {
    const state = start();
    const step = moveStep(
      state,
      {
        playerId: 7,
        from: { zone: BENCH.id, index: indexIn(state.placement.bench, 7) },
        to: { zone: FLOOR.id, index: indexIn(state.placement.floor, 4) },
      },
      names,
    );
    expect(step.ok).toBe(true);
    if (!step.ok) return;
    expect(minutesOf(step.state, 7)).toBe(32);
    expect(minutesOf(step.state, 4)).toBe(22);
    expect(step.state.note.message).toBe(
      "Ajay Mitchell and Isaiah Hartenstein trade places and minutes.",
    );
    expect(total(step.state.slots)).toBeCloseTo(total(SLOTS), 6);
  });

  it("changes no minutes when two players on the floor swap places", () => {
    const state = start();
    const step = moveStep(
      state,
      {
        playerId: 1,
        from: { zone: FLOOR.id, index: indexIn(state.placement.floor, 1) },
        to: { zone: FLOOR.id, index: indexIn(state.placement.floor, 4) },
      },
      names,
    );
    expect(step.ok).toBe(true);
    if (!step.ok) return;
    expect(step.state.slots).toEqual(SLOTS);
    expect(step.state.note.message).toBe("Alex Caruso and Isaiah Hartenstein swap places.");
  });

  it("changes no minutes when a player moves to an empty place", () => {
    const state = start(SLOTS, [1, 2, 3, 5]);
    const step = moveStep(
      state,
      {
        playerId: 6,
        from: { zone: BENCH.id, index: indexIn(state.placement.bench, 6) },
        to: { zone: FLOOR.id, index: state.placement.floor?.indexOf(null) ?? -1 },
      },
      names,
    );
    expect(step.ok).toBe(true);
    if (!step.ok) return;
    expect(minutesOf(step.state, 6)).toBe(26);
    expect(step.state.note.deltas).toEqual({});
  });

  it("refuses a move the board refuses, and says why", () => {
    const state = start();
    const step = moveStep(
      state,
      { playerId: 7, from: { zone: BENCH.id, index: 0 }, to: { zone: "nowhere", index: 0 } },
      names,
    );
    expect(step.ok).toBe(false);
  });
});

describe("adding, removing and setting minutes", () => {
  it("adds a player to the bench with the minutes given and keeps the team at 240", () => {
    const step = addStep(start(), 9, 12, null, "Player 9");
    expect(step.ok).toBe(true);
    if (!step.ok) return;
    expect(minutesOf(step.state, 9)).toBe(12);
    expect(step.state.placement.bench).toContain(9);
    expect(total(step.state.slots)).toBeCloseTo(240, 1);
  });

  it("says a player who joins with no minutes must be given some", () => {
    const step = addStep(start(), 9, 0, null, "Player 9");
    expect(step.ok).toBe(true);
    if (!step.ok) return;
    expect(step.state.note.message).toBe("Player 9 joins with 0 minutes. Set the minutes below.");
  });

  it("says the minutes the new player really has, when the team has room and the player rises to fill it", () => {
    const empty: Slot[] = [1, 2, 3, 4].map((playerId) => ({ playerId, minutes: 0 }));
    const step = addStep(start(empty), 9, 0, null, "Player 9");
    expect(step.ok).toBe(true);
    if (!step.ok) return;
    expect(minutesOf(step.state, 9)).toBe(48);
    expect(step.state.note.message).toBe("Player 9 joins the bench with 48.0 minutes.");
    expect(total(step.state.slots)).toBeCloseTo(240, 1);
  });

  it("refuses a player who is already on the team", () => {
    expect(addStep(start(), 1, 10, null, "Alex Caruso").ok).toBe(false);
  });

  it.each([20, 33])("adds, removes and keeps a team of %i players at 240 minutes", (count) => {
    const each = 240 / count;
    const big: Slot[] = Array.from({ length: count }, (_, i) => ({ playerId: 100 + i, minutes: each }));
    const added = addStep(start(big), 999, 0, null, "Player 999");
    expect(added.ok).toBe(true);
    if (!added.ok) return;
    expect(added.state.slots).toHaveLength(count + 1);
    expect(added.state.placement.bench).toContain(999);
    const removed = removeStep(added.state, 100, "Player 100");
    expect(removed.slots).toHaveLength(count);
    expect(total(removed.slots)).toBeCloseTo(240, 6);
  });

  it("removes a player and keeps the team at 240 by sharing that player's minutes", () => {
    const state = removeStep(start(), 4, "Isaiah Hartenstein");
    expect(state.placement.floor).not.toContain(4);
    expect(state.slots.some((s) => s.playerId === 4)).toBe(false);
    expect(total(state.slots)).toBeCloseTo(240, 1);
  });

  it("records the change of the others as deltas that sum to zero", () => {
    const state = setMinutesStep(start(), 1, 46, "Alex Caruso");
    expect(minutesOf(state, 1)).toBe(46);
    const deltas = Object.values(state.note.deltas);
    expect(deltas.reduce((sum, d) => sum + d, 0)).toBeCloseTo(0, 6);
    expect(state.note.deltas[1]).toBeCloseTo(6, 6);
  });
});

describe("the team's real roster", () => {
  const OKC: Team = { id: 1, abbr: "OKC", city: "Oklahoma City", name: "Thunder", pace: 100, roster: SLOTS };
  const BOS: Team = { id: 2, abbr: "BOS", city: "Boston", name: "Celtics", pace: 99, roster: [] };
  const teams: TeamsFile = { season: "2025-26", asOf: "2025-10-20", teams: [OKC, BOS] };

  it("is the real one when the players and minutes match, and not after a change", () => {
    expect(isRealRoster(SLOTS, OKC)).toBe(true);
    expect(isRealRoster(setMinutesStep(start(), 1, 46, "x").slots, OKC)).toBe(false);
  });

  it("is untouched only when the roster and the floor are the real ones", () => {
    expect(untouched(start(), OKC)).toBe(true);
    expect(untouched(start(SLOTS, [1, 2, 3, 6, 7]), OKC)).toBe(false);
  });

  it("states the real net rating of the season from field.json", () => {
    const field: FieldFile = {
      seasons: [
        { season: "2025-26", teamId: 1, abbr: "OKC", name: "Thunder", net: 10.14, ortg: 118, drtg: 108 },
      ],
    };
    expect(realNetSentence(field, "2025-26", OKC)).toBe(
      "In 2025-26 this team was really +10.1.",
    );
    expect(realNetSentence({ seasons: [] }, "2025-26", OKC)).toBe(null);
  });

  it("picks the newest season's best net rating among the teams it knows", () => {
    const field: FieldFile = {
      seasons: [
        { season: "2024-25", teamId: 2, abbr: "BOS", name: "Celtics", net: 20, ortg: 0, drtg: 0 },
        { season: "2025-26", teamId: 1, abbr: "OKC", name: "Thunder", net: 7.5, ortg: 0, drtg: 0 },
        { season: "2025-26", teamId: 2, abbr: "BOS", name: "Celtics", net: 9, ortg: 0, drtg: 0 },
        { season: "2025-26", teamId: 99, abbr: "XXX", name: "Nobody", net: 30, ortg: 0, drtg: 0 },
      ],
    };
    expect(firstVisitPick(field, teams)).toEqual({ season: "2025-26", teamId: 2 });
  });
});

describe("the answer a state is kept under", () => {
  it("is keyed by season and team, so another year of the same franchise has another key", () => {
    expect(answerPrefix({ season: "2025-26", team: 1 })).toBe("2025-26|1|");
    expect(answerPrefix({ season: "2012-13", team: 1 })).toBe("2012-13|1|");
    const oldKey = `${answerPrefix({ season: "2025-26", team: 1 })}encoded`;
    expect(oldKey.startsWith(answerPrefix({ season: "2012-13", team: 1 }))).toBe(false);
  });
});

describe("the dialog headings name the editor they belong to", () => {
  it("adds the side of a named editor, and leaves the heading alone for a lone team", () => {
    expect(dialogHeading("Choose a team", "Home team")).toBe("Choose a team, home");
    expect(dialogHeading("Add a player to the bench", "Away team")).toBe("Add a player to the bench, away");
    expect(dialogHeading("Choose a team", "Team")).toBe("Choose a team");
  });
});

describe("an editor view carries its season's teams and places", () => {
  const OKC: SeasonTeam = { id: 1, abbr: "OKC", city: "Oklahoma City", name: "Thunder", pace: 100, roster: SLOTS, conf: "West", record: null };

  it("carries the teams of its season and the places", () => {
    const view = viewOf(start(), [OKC]);
    expect(view.teams).toEqual([OKC]);
    expect(view.placement).toEqual(start().placement);
  });
});

describe("a report is for a change of the roster, not of the teams or the dialogs", () => {
  it("is the same when only the note changes", () => {
    const roster = start();
    expect(sameRoster(roster, { ...roster, note: { message: "Took back.", deltas: {} } })).toBe(true);
  });

  it("is different when the team, the season, the minutes or a place changes", () => {
    const roster = start();
    expect(sameRoster(roster, { ...roster, team: 2 })).toBe(false);
    expect(sameRoster(roster, { ...roster, season: "2012-13" })).toBe(false);
    expect(sameRoster(roster, setMinutesStep(roster, 1, 46, "Alex Caruso"))).toBe(false);
    const bench = [...(roster.placement[BENCH.id] ?? [])];
    expect(sameRoster(roster, { ...roster, placement: { ...roster.placement, [BENCH.id]: bench.reverse() } })).toBe(false);
  });
});

describe("the season a state is from", () => {
  it("is kept by every change to the roster", () => {
    const base = start();
    expect(addStep(base, 9, 12, null, "Player 9")).toMatchObject({ ok: true, state: { season: "2025-26" } });
    expect(removeStep(base, 4, "Isaiah Hartenstein").season).toBe("2025-26");
    expect(setMinutesStep(base, 1, 46, "Alex Caruso").season).toBe("2025-26");
    const floor = base.placement[FLOOR.id] ?? [];
    const from = floor.indexOf(1);
    const to = from === 0 ? 1 : 0;
    expect(moveStep(base, { playerId: 1, from: { zone: FLOOR.id, index: from }, to: { zone: FLOOR.id, index: to } }, names)).toMatchObject({ ok: true, state: { season: "2025-26" } });
  });

  it("names the real net rating of the season it is given, and of no other", () => {
    const field: FieldFile = {
      seasons: [
        { season: "2012-13", teamId: 1, abbr: "OKC", name: "Thunder", net: -2.04, ortg: 0, drtg: 0 },
      ],
    };
    const OKC: Team = { id: 1, abbr: "OKC", city: "Oklahoma City", name: "Thunder", pace: 100, roster: SLOTS };
    expect(realNetSentence(field, "2012-13", OKC)).toBe("In 2012-13 this team was really \u22122.0.");
    expect(realNetSentence(field, "2025-26", OKC)).toBe(null);
  });
});

describe("the state the editor reports", () => {
  const OKC: SeasonTeam = { id: 1, abbr: "OKC", city: "Oklahoma City", name: "Thunder", pace: 100, roster: SLOTS, conf: "West", record: null };

  it("says the team and whether its roster is the real one", () => {
    const view = viewOf(start(), [OKC]);
    expect(view.team).toBe(OKC);
    expect(view.real).toBe(true);
    expect(view.untouched).toBe(true);
    expect(view.state).toEqual({ team: 1, season: "2025-26", slots: SLOTS, floor: expect.any(Array) });
    expect([...view.state.floor].sort()).toEqual([1, 2, 3, 4, 5]);
  });

  it("is not the real roster once a minute changes, and the team is undefined when the season has none", () => {
    const edited = setMinutesStep(start(), 1, 46, "Alex Caruso");
    expect(viewOf(edited, [OKC]).real).toBe(false);
    expect(viewOf(start(), []).team).toBe(undefined);
    expect(viewOf(start(), []).real).toBe(false);
  });
});

describe("the words of the title and the note", () => {
  it("names the team and the season, and says when a roster is edited", () => {
    expect(teamTitle("Miami", "2012-13", true)).toBe("Miami, 2012-13");
    expect(teamTitle("Miami", "2012-13", false)).toBe("Miami 2012-13, your version");
  });

  it("says the date of the rosters of the season in progress, with no time zone shift", () => {
    expect(teamNote({ season: "2026-27", current: "2026-27", newestFull: "2025-26", asOf: "2026-12-26" })).toBe(
      "Rosters of 26 December 2026, minutes so far this season.",
    );
    expect(asOfWords("2026-01-01")).toBe("1 January 2026");
  });

  it("speaks of the newest full season as before, and of older seasons against today's league", () => {
    const pages = { current: "2026-27", newestFull: "2025-26", asOf: "2026-12-26" };
    expect(teamNote({ ...pages, season: "2025-26" })).toBe(
      "How good this group should be from here, not how it did in 2025-26.",
    );
    expect(teamNote({ ...pages, season: "2012-13" })).toBe(
      "How good this group should be against today's league, with one rating per player for all his years.",
    );
  });
});

describe("the five on the floor", () => {
  it("says the usage and what bringing it to 100% changes", () => {
    expect(fiveSentence({ total: 1.08, effect: -1.2 })).toBe(
      "The five on the floor would use 108% of the ball together. Bringing that to 100% costs about 1.2 points per 100 possessions. This is not in the rating above. Usage is from box scores.",
    );
    expect(fiveSentence({ total: 0.95, effect: 2.5 })).toBe(
      "The five on the floor would use 95% of the ball together. Bringing that to 100% adds about 2.5 points per 100 possessions. This is not in the rating above. Usage is from box scores.",
    );
  });

  it("says nothing when the five are not known", () => {
    expect(fiveSentence(null)).toBe(null);
  });

  it("says only the usage when it rounds to 100%, with no second sentence", () => {
    expect(fiveSentence({ total: 1.004, effect: -1.2 })).toBe("The five on the floor would use 100% of the ball together. Usage is from box scores.");
  });

  it("says a change too small to show changes almost nothing", () => {
    expect(fiveSentence({ total: 1.08, effect: 0.01 })).toBe(
      "The five on the floor would use 108% of the ball together. Bringing that to 100% changes almost nothing. This is not in the rating above. Usage is from box scores.",
    );
  });
});

describe("the player swap", () => {
  it("says a change in words for every sign", () => {
    expect(changeWords({ point: 2.1, lo: -1, hi: 5.2 })).toBe(
      "Better by 2.1, likely between 1.0 worse and 5.2 better.",
    );
    expect(changeWords({ point: -1, lo: -3, hi: 0.5 })).toBe(
      "Worse by 1.0, likely between 3.0 worse and 0.5 better.",
    );
    expect(changeWords({ point: 0, lo: -1, hi: 1 })).toBe(
      "No change, likely between 1.0 worse and 1.0 better.",
    );
  });

  it("puts a ring where the player going out stands on the court", () => {
    const five = courtFive(SLOTS, 4, posOf);
    expect(five.floor).toContain(null);
    expect(five.floor.filter((id) => id !== null).sort((a, b) => (a ?? 0) - (b ?? 0))).toEqual([1, 2, 3, 5]);
    expect(five.bench).toEqual([6, 7, 8]);
  });

  it("lets the player going out stand in for the lowest of the five when that player is not in it", () => {
    const five = courtFive(SLOTS, 7, posOf);
    // The lowest of the top five, Chet Holmgren at 30, leaves the court for the bench.
    expect(five.bench).toContain(5);
    expect(five.floor.filter((id) => id !== null).sort((a, b) => (a ?? 0) - (b ?? 0))).toEqual([1, 2, 3, 4]);
    expect(five.floor).toContain(null);
  });

  it("names the unrated players who are in the swap", () => {
    expect(unratedSentence([])).toBe(null);
    expect(unratedSentence(["Luguentz Dort"])).toBe("Luguentz Dort has no rating and counts as 0.");
    expect(unratedSentence(["Luguentz Dort", "Ajay Mitchell"])).toBe(
      "Luguentz Dort and Ajay Mitchell have no rating and count as 0.",
    );
  });

  it("gives the incoming player the minutes of the one going out", () => {
    expect(minutesSentence("Jrue Holiday", "Cason Wallace", 24.8)).toBe(
      "Jrue Holiday takes the 24.8 minutes of Cason Wallace.",
    );
  });
});

describe("a swap link", () => {
  const onTeam = new Set([1, 2, 3]);

  it("keeps both players when the one going out is on the team and the one coming in is not", () => {
    expect(checkSwapLink(1, 9, onTeam)).toEqual({ out: 1, incoming: 9 });
  });

  it("drops the one coming in when that player is already on the team", () => {
    expect(checkSwapLink(1, 2, onTeam)).toEqual({ out: 1, incoming: null });
  });

  it("drops the one going out when that player is not on the team", () => {
    expect(checkSwapLink(9, 10, onTeam)).toEqual({ out: null, incoming: 10 });
  });

  it("keeps nothing that is not a player", () => {
    expect(checkSwapLink(null, null, onTeam)).toEqual({ out: null, incoming: null });
  });
});

describe("the links from a built team to the two simulators", () => {
  // The team as the board holds it: two players, minutes in tenths, one of them on the floor.
  const BUILT: TeamState = {
    team: 1,
    season: "2026-27",
    slots: [
      { playerId: 7, minutes: 34.5 },
      { playerId: 8, minutes: 13.5 },
    ],
    floor: [7],
  };
  const KNOWN: KnownIds = {
    players: new Set([7, 8]),
    eraPlayers: new Set<number>(),
    teams: new Set([1]),
    seasons: new Set(["2026-27"]),
  };
  /** The query of a link, decoded as the page that opens it decodes it. */
  const queryOf = (href: string): string => href.slice(href.indexOf("?") + 1);

  it("plays the built team on the Simulator's home side, with its year and minutes", () => {
    const href = simulatorLinkOf(BUILT);
    expect(href.startsWith("/simulator/?")).toBe(true);
    const { state, dropped } = decodeSim(queryOf(href), KNOWN);
    expect(dropped).toEqual([]);
    expect(state.home).toEqual({ team: 1, season: "2026-27", slots: BUILT.slots });
    expect(state.away.team).toBeNull();
  });

  it("plays the built team in its own year on the Season simulator, with its floor and minutes", () => {
    const href = seasonLinkOf(BUILT);
    expect(href.startsWith("/season/?")).toBe(true);
    const { state, dropped } = decodeSeason(queryOf(href), KNOWN);
    expect(dropped).toEqual([]);
    expect(state.team).toBe(1);
    expect(state.season).toBe("2026-27");
    expect(state.slots).toEqual(BUILT.slots);
    expect(state.floor).toEqual([7]);
    expect(state.in).toBe("2026-27");
    expect(state.replaces).toBeNull();
  });

  it("gives the two links in the order the page shows them: the Simulator first", () => {
    const links = playLinkOf(BUILT);
    expect(links.map((link) => link.label)).toEqual([
      "Play this team in the Simulator",
      "Play a season with this team",
    ]);
    expect(links.map((link) => link.href)).toEqual([simulatorLinkOf(BUILT), seasonLinkOf(BUILT)]);
  });
});
