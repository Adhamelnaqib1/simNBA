import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { dropPlace } from "@/components/board/dropTarget";
import { FIVE_SPOTS, tagSide } from "@/components/board/spots";
import { addPlayer, applyMove } from "@/components/board/moves";
import { startBoardChecked, stepAdd, stepMove, stepReplace, stepUndo, startBoard } from "@/components/board/history";
import type { BoardState } from "@/components/board/history";
import { hasMoreAfter, trayLayout } from "@/components/board/trayFit";
import {
  emptyPlaceLabel,
  magnetLabel,
  positionText,
  splitName,
  tagLabels,
} from "@/components/board/labels";
import type { Move, Placement, Zone } from "@/components/board/types";

const zones: readonly Zone[] = [
  { id: "floor", kind: "spots", label: "Floor", phrase: "the floor", places: 5 },
  { id: "bench", kind: "tray", label: "Bench", phrase: "the bench" },
  { id: "lane", kind: "tray", label: "Trade lane", phrase: "the trade lane" },
];

function base(): Placement {
  return { floor: [1, 2, null, null, 5], bench: [6, 7], lane: [] };
}

function mv(playerId: number, from: [string, number], to: [string, number]): Move {
  return { playerId, from: { zone: from[0], index: from[1] }, to: { zone: to[0], index: to[1] } };
}

function expectOk(result: ReturnType<typeof applyMove>): Placement {
  if (!result.ok) throw new Error(`expected a move, got refusal: ${result.reason}`);
  return result.placement;
}

function expectRefused(result: ReturnType<typeof applyMove>): string {
  if (result.ok) throw new Error("expected a refusal");
  expect(result.reason.length).toBeGreaterThan(0);
  return result.reason;
}

describe("applyMove", () => {
  it("moves a player to an empty spot", () => {
    const next = expectOk(applyMove(zones, base(), mv(1, ["floor", 0], ["floor", 2])));
    expect(next.floor).toEqual([null, 2, 1, null, 5]);
    expect(next.bench).toEqual([6, 7]);
  });

  it("swaps two players when the target spot is taken", () => {
    const next = expectOk(applyMove(zones, base(), mv(1, ["floor", 0], ["floor", 4])));
    expect(next.floor).toEqual([5, 2, null, null, 1]);
  });

  it("swaps a bench player with a spot player, the spot player goes to the bench place", () => {
    const next = expectOk(applyMove(zones, base(), mv(6, ["bench", 0], ["floor", 1])));
    expect(next.floor).toEqual([1, 6, null, null, 5]);
    expect(next.bench).toEqual([2, 7]);
  });

  it("moves a bench player to an empty spot", () => {
    const next = expectOk(applyMove(zones, base(), mv(7, ["bench", 1], ["floor", 2])));
    expect(next.floor).toEqual([1, 2, 7, null, 5]);
    expect(next.bench).toEqual([6]);
  });

  it("inserts a spot player into the tray at the index and does not displace anyone", () => {
    const next = expectOk(applyMove(zones, base(), mv(1, ["floor", 0], ["bench", 1])));
    expect(next.bench).toEqual([6, 1, 7]);
    expect(next.floor).toEqual([null, 2, null, null, 5]);
  });

  it("moves a tray player to the end of the tray", () => {
    const next = expectOk(applyMove(zones, base(), mv(6, ["bench", 0], ["bench", 2])));
    expect(next.bench).toEqual([7, 6]);
  });

  it("moves a tray player earlier in the same tray", () => {
    const next = expectOk(applyMove(zones, base(), mv(7, ["bench", 1], ["bench", 0])));
    expect(next.bench).toEqual([7, 6]);
  });

  it("returns the same placement when a player is dropped where the player already is", () => {
    const start = base();
    const next = expectOk(applyMove(zones, start, mv(2, ["floor", 1], ["floor", 1])));
    expect(next).toEqual(start);
  });

  it("does not change the placement it was given", () => {
    const start = base();
    applyMove(zones, start, mv(1, ["floor", 0], ["floor", 4]));
    expect(start).toEqual(base());
  });

  it("refuses an unknown zone with a plain reason", () => {
    expectRefused(applyMove(zones, base(), mv(1, ["floor", 0], ["court", 0])));
  });

  it("refuses an index that is not on the board", () => {
    expectRefused(applyMove(zones, base(), mv(1, ["floor", 0], ["floor", 5])));
    expectRefused(applyMove(zones, base(), mv(6, ["bench", 0], ["bench", 3])));
    expectRefused(applyMove(zones, base(), mv(6, ["bench", -1], ["floor", 0])));
  });

  it("refuses a player who is not on the board", () => {
    expectRefused(applyMove(zones, base(), mv(99, ["floor", 0], ["floor", 3])));
  });

  it("refuses a player who is on the board but not at the place named", () => {
    expectRefused(applyMove(zones, base(), mv(2, ["floor", 0], ["floor", 3])));
  });

  it("never leaves a player in two places after any sequence of moves", () => {
    let current = base();
    const steps: Move[] = [
      mv(1, ["floor", 0], ["bench", 0]),
      mv(6, ["bench", 1], ["floor", 0]),
      mv(5, ["floor", 4], ["bench", 2]),
      mv(7, ["bench", 0], ["lane", 0]),
      mv(2, ["floor", 1], ["lane", 0]),
    ];
    for (const step of steps) {
      const result = applyMove(zones, current, step);
      if (result.ok) current = result.placement;
    }
    const ids = Object.values(current)
      .flat()
      .filter((id): id is number => id !== null);
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe("addPlayer", () => {
  it("adds a player to an empty spot", () => {
    const next = expectOk(addPlayer(zones, base(), 9, { zone: "floor", index: 2 }));
    expect(next.floor).toEqual([1, 2, 9, null, 5]);
  });

  it("inserts a player into the tray at the index", () => {
    const next = expectOk(addPlayer(zones, base(), 9, { zone: "bench", index: 1 }));
    expect(next.bench).toEqual([6, 9, 7]);
  });

  it("refuses a player who is already on the board, anywhere", () => {
    expectRefused(addPlayer(zones, base(), 2, { zone: "bench", index: 0 }));
    expectRefused(addPlayer(zones, base(), 7, { zone: "lane", index: 0 }));
  });

  it("refuses a taken spot rather than pushing its player off the board", () => {
    expectRefused(addPlayer(zones, base(), 9, { zone: "floor", index: 1 }));
  });

  it("refuses an unknown zone or an index that is not on the board", () => {
    expectRefused(addPlayer(zones, base(), 9, { zone: "court", index: 0 }));
    expectRefused(addPlayer(zones, base(), 9, { zone: "bench", index: 3 }));
  });
});

describe("board history", () => {
  const names = new Map<number, string>([
    [1, "Dario Velasquez"],
    [2, "Pell Ostrander"],
    [5, "Ty Harlow"],
    [6, "Ben Harlow"],
    [7, "Ilse Brannock"],
    [9, "Sami Kowal"],
  ]);
  const start: BoardState = startBoard(base());

  it("undoes moves one step at a time, many steps deep", () => {
    let state = start;
    state = stepMove(zones, names, state, mv(1, ["floor", 0], ["floor", 3])).state;
    state = stepMove(zones, names, state, mv(7, ["bench", 1], ["bench", 0])).state;
    state = stepMove(zones, names, state, mv(2, ["floor", 1], ["lane", 0])).state;
    expect(stepUndo(state).placement).toEqual({ floor: [null, 2, null, 1, 5], bench: [7, 6], lane: [] });
    state = stepUndo(state);
    state = stepUndo(state);
    state = stepUndo(state);
    expect(state.placement).toEqual(base());
    expect(state.past).toEqual([]);
  });

  it("does not add an undo step when the player is dropped where the player is", () => {
    const step = stepMove(zones, names, start, mv(2, ["floor", 1], ["floor", 1]));
    expect(step.ok).toBe(true);
    expect(step.state.past).toEqual([]);
  });

  it("keeps the board and adds no undo step when a move is refused, and says why", () => {
    const step = stepMove(zones, names, start, mv(1, ["floor", 0], ["court", 0]));
    expect(step.ok).toBe(false);
    expect(step.state.placement).toEqual(base());
    expect(step.state.past).toEqual([]);
    expect(step.state.message.length).toBeGreaterThan(0);
  });

  it("refuses a move the page does not allow, with the page's reason", () => {
    const guard = (m: Move) => (m.playerId === 7 ? "Ilse Brannock is injured and stays on the bench." : null);
    const step = stepMove(zones, names, start, mv(7, ["bench", 1], ["floor", 2]), guard);
    expect(step.ok).toBe(false);
    expect(step.state.message).toBe("Ilse Brannock is injured and stays on the bench.");
    expect(step.state.placement).toEqual(base());
  });

  it("refuses adding a player who is already on the board, and says so", () => {
    const step = stepAdd(zones, names, start, 1, { zone: "bench", index: 0 });
    expect(step.ok).toBe(false);
    expect(step.state.message.length).toBeGreaterThan(0);
    expect(step.state.placement).toEqual(base());
  });

  it("adds a player and makes the add undoable", () => {
    const step = stepAdd(zones, names, start, 9, { zone: "bench", index: 0 });
    expect(step.ok).toBe(true);
    expect(stepUndo(step.state).placement).toEqual(base());
  });

  it("does nothing when there is nothing to undo, and says so", () => {
    const state = stepUndo(start);
    expect(state.placement).toEqual(base());
    expect(state.message).toBe("Nothing to undo.");
  });

  it("replaces the whole placement as one undoable step", () => {
    const next = stepReplace(zones, start, { floor: [9, null, null, null, null], bench: [], lane: [] });
    expect(next.ok).toBe(true);
    expect(next.state.placement.floor).toEqual([9, null, null, null, null]);
    expect(stepUndo(next.state).placement).toEqual(base());
  });

  it("refuses a replacement that puts one player in two places, and keeps the board", () => {
    const step = stepReplace(zones, start, { floor: [9, null, null, null, null], bench: [9], lane: [] }, "", names);
    expect(step.ok).toBe(false);
    expect(step.state.message).toMatch(/Sami Kowal/);
    expect(step.state.placement).toEqual(base());
    expect(step.state.past).toEqual(start.past);
  });

  it("refuses a replacement with a zone the board does not have", () => {
    const step = stepReplace(zones, start, { floor: [9, null, null, null, null], bench: [], lane: [], bogus: [] });
    expect(step.ok).toBe(false);
    expect(step.state.placement).toEqual(base());
  });

  it("refuses a replacement with more players on the spots than the spots hold", () => {
    const step = stepReplace(zones, start, { floor: [1, 2, 3, 4, 5, 9], bench: [], lane: [] });
    expect(step.ok).toBe(false);
    expect(step.state.placement).toEqual(base());
  });

  it("pads a spots zone to its places, so a short list still has five places", () => {
    const step = stepReplace(zones, start, { floor: [9], bench: [], lane: [] });
    expect(step.ok).toBe(true);
    expect(step.state.placement.floor).toEqual([9, null, null, null, null]);
  });

  it("refuses a starting placement with a player twice, and starts empty with the reason", () => {
    const state = startBoardChecked(zones, { floor: [1, 1, null, null, null], bench: [], lane: [] }, names);
    expect(state.message).toMatch(/Dario Velasquez/);
    expect(state.placement.floor).toEqual([null, null, null, null, null]);
  });

  it("says in plain words what moved", () => {
    const moved = (m: Move, from: BoardState = start) => stepMove(zones, names, from, m).state.message;
    expect(moved(mv(1, ["floor", 0], ["floor", 3]))).toBe("Dario Velasquez moved to the left wing.");
    expect(moved(mv(1, ["floor", 0], ["floor", 4]))).toBe("Dario Velasquez and Ty Harlow changed places.");
    expect(moved(mv(6, ["bench", 0], ["floor", 1]))).toBe(
      "Ben Harlow moved to the right wing, in place of Pell Ostrander, who is now on the bench.",
    );
    expect(moved(mv(1, ["floor", 0], ["bench", 1]))).toBe("Dario Velasquez moved to the bench.");
  });
});

describe("tag names", () => {
  it("splits a name into first and last, the last name keeps its suffix", () => {
    expect(splitName("Dario Velasquez")).toEqual({ first: "Dario", last: "Velasquez" });
    expect(splitName("Thaddeus Montgomery-Okonkwo-Lindqvist III")).toEqual({
      first: "Thaddeus",
      last: "Montgomery-Okonkwo-Lindqvist III",
    });
    expect(splitName("Frenkie Van Dijk")).toEqual({ first: "Frenkie", last: "Van Dijk" });
  });

  it("uses the last name when nobody else on the table shares it", () => {
    const labels = tagLabels([
      { id: 1, name: "Dario Velasquez" },
      { id: 2, name: "Pell Ostrander" },
    ]);
    expect(labels.get(1)).toBe("Velasquez");
    expect(labels.get(2)).toBe("Ostrander");
  });

  it("adds the first initial when two players on the table share a last name", () => {
    const labels = tagLabels([
      { id: 1, name: "Jordan Hale" },
      { id: 2, name: "Jamal Hale" },
      { id: 3, name: "Pell Ostrander" },
    ]);
    expect(labels.get(1)).toBe("Jo. Hale");
    expect(labels.get(2)).toBe("Ja. Hale");
    expect(labels.get(3)).toBe("Ostrander");
  });

  it("adds more letters when the initial clashes", () => {
    const labels = tagLabels([
      { id: 1, name: "Jaylen Williams" },
      { id: 2, name: "J. Williams" },
    ]);
    expect(labels.get(1)).toBe("Ja. Williams");
    expect(labels.get(2)).toBe("J. Williams");
  });

  it("keeps a suffix with the last name", () => {
    const labels = tagLabels([{ id: 1, name: "Thaddeus Montgomery-Okonkwo-Lindqvist III" }]);
    expect(labels.get(1)).toBe("Montgomery-Okonkwo-Lindqvist III");
  });

  it("a tray is plain while every name fits the room whole, the landing place included", () => {
    expect(trayLayout(312, 312, 200)).toBe("plain");
    expect(trayLayout(312, 313, 200)).toBe("cut");
  });

  it("a tray cuts its names while the cut names fit the room, and scrolls only past that", () => {
    expect(trayLayout(312, 400, 312)).toBe("cut");
    expect(trayLayout(312, 400, 313)).toBe("scroll");
  });

  it("a wider room takes the same tray from scroll to plain, and never back", () => {
    expect(trayLayout(320, 500, 400)).toBe("scroll");
    expect(trayLayout(400, 500, 400)).toBe("cut");
    expect(trayLayout(500, 500, 400)).toBe("plain");
  });

  it("a tray shows more to the right until the last item is in view", () => {
    expect(hasMoreAfter(900, 12, 0, 358)).toBe(true);
    expect(hasMoreAfter(900, 12, 554, 358)).toBe(false);
    expect(hasMoreAfter(900, 12, 552, 358)).toBe(true);
  });

  it("gives the position letters, or a plain unknown", () => {
    expect(positionText("G")).toEqual({ text: "G", two: false, phrase: "position G" });
    expect(positionText("G-F")).toEqual({ text: "G-F", two: true, phrase: "position G-F" });
    expect(positionText(null)).toEqual({ text: "?", two: false, phrase: "position unknown" });
  });

  it("builds the accessible name with the full name, position and place", () => {
    expect(
      magnetLabel({ name: "Ben Harlow", pos: "G-F", rated: true }, "on the left wing", "Tap to pick up."),
    ).toBe("Ben Harlow, position G-F, on the left wing. Tap to pick up.");
    expect(
      magnetLabel({ name: "Ilse Brannock", pos: null, rated: false }, "on the bench", "Tap to pick up."),
    ).toBe("Ilse Brannock, position unknown, no rating, on the bench. Tap to pick up.");
  });
});

describe("tray moves land where the drop says, also when moving forward", () => {
  const bench = { id: "bench", kind: "tray" as const, label: "Bench", phrase: "the bench" };
  const placed = (result: ReturnType<typeof applyMove>): Placement => {
    if (!result.ok) throw new Error(result.reason);
    return result.placement;
  };

  it("lands before the player the drop named when the move goes forward in the same tray", () => {
    const result = applyMove([bench], { bench: [1, 2, 3, 4] }, {
      playerId: 1,
      from: { zone: "bench", index: 0 },
      to: { zone: "bench", index: 2 },
    });
    expect(placed(result).bench).toEqual([2, 1, 3, 4]);
  });

  it("lands before the player the drop named when the move goes back in the same tray", () => {
    const result = applyMove([bench], { bench: [1, 2, 3, 4] }, {
      playerId: 4,
      from: { zone: "bench", index: 3 },
      to: { zone: "bench", index: 1 },
    });
    expect(placed(result).bench).toEqual([1, 4, 2, 3]);
  });

  it("moves to the end of the tray when the drop is on the end slot", () => {
    const result = applyMove([bench], { bench: [1, 2, 3, 4] }, {
      playerId: 1,
      from: { zone: "bench", index: 0 },
      to: { zone: "bench", index: 4 },
    });
    expect(placed(result).bench).toEqual([2, 3, 4, 1]);
  });
});

describe("drop places", () => {
  const diameter = 52;
  const spots = [
    { place: { zone: "floor", index: 0 }, centre: { x: 100, y: 100 } },
    { place: { zone: "floor", index: 1 }, centre: { x: 300, y: 100 } },
  ];
  const bench = {
    zone: "bench",
    rect: { left: 0, top: 200, right: 400, bottom: 280 },
    discs: [
      { place: { zone: "bench", index: 0 }, centre: { x: 40, y: 240 } },
      { place: { zone: "bench", index: 1 }, centre: { x: 100, y: 240 } },
    ],
    end: { place: { zone: "bench", index: 2 }, centre: { x: 160, y: 240 } },
  };

  it("takes the nearest spot within one disc diameter", () => {
    expect(dropPlace({ x: 130, y: 110 }, diameter, spots, [])).toEqual({ zone: "floor", index: 0 });
    expect(dropPlace({ x: 280, y: 100 }, diameter, spots, [])).toEqual({ zone: "floor", index: 1 });
  });

  it("finds no spot further than one disc diameter from the disc's centre", () => {
    expect(dropPlace({ x: 100 + 52, y: 100 }, diameter, spots, [])).toEqual({ zone: "floor", index: 0 });
    expect(dropPlace({ x: 100 + 53, y: 100 }, diameter, spots, [])).toBeNull();
  });

  it("a disc in a tray means before that player", () => {
    expect(dropPlace({ x: 96, y: 236 }, diameter, [], [bench])).toEqual({ zone: "bench", index: 1 });
  });

  it("between two players the nearest one sideways counts, however far apart they are and however low the drop", () => {
    const wide = {
      ...bench,
      discs: [
        { place: { zone: "bench", index: 0 }, centre: { x: 40, y: 240 } },
        { place: { zone: "bench", index: 1 }, centre: { x: 171, y: 240 } },
      ],
      end: { place: { zone: "bench", index: 2 }, centre: { x: 302, y: 240 } },
    };
    // The discs are 131px apart, so their midpoint, at 105.5, is further than one disc from both.
    for (const y of [202, 240, 278]) {
      expect(dropPlace({ x: 105, y }, 44, [], [wide]), `left of the middle, y ${y}`).toEqual({ zone: "bench", index: 0 });
      expect(dropPlace({ x: 106, y }, 44, [], [wide]), `right of the middle, y ${y}`).toEqual({ zone: "bench", index: 1 });
      expect(dropPlace({ x: 236, y }, 44, [], [wide]), `nearer to the last player, y ${y}`).toEqual({ zone: "bench", index: 1 });
      expect(dropPlace({ x: 237, y }, 44, [], [wide]), `nearer to the end slot, y ${y}`).toEqual({ zone: "bench", index: 2 });
    }
    expect(dropPlace({ x: 2, y: 240 }, 44, [], [wide]), "before the first player").toEqual({ zone: "bench", index: 0 });
  });

  it("in a tray that shows no end slot, only a drop past the last player is the end", () => {
    const closed = { ...bench, end: null };
    expect(dropPlace({ x: 99, y: 240 }, diameter, [], [closed])).toEqual({ zone: "bench", index: 1 });
    expect(dropPlace({ x: 101, y: 240 }, diameter, [], [closed])).toEqual({ zone: "bench", index: 2 });
    expect(dropPlace({ x: 101, y: 240 }, diameter, [], [{ ...closed, discs: [] }])).toEqual({ zone: "bench", index: 0 });
  });

  it("the rest of the tray area means the end of the bench", () => {
    expect(dropPlace({ x: 350, y: 250 }, diameter, [], [bench])).toEqual({ zone: "bench", index: 2 });
  });

  it("outside every place and tray there is no drop", () => {
    expect(dropPlace({ x: 4, y: 4 }, diameter, spots, [bench])).toBeNull();
  });

  it("the tray the disc's centre is in decides: a disc of another tray scrolled out of sight is no target", () => {
    // The other tray's disc sits just outside its own box, near the bench's right edge.
    const lane = {
      zone: "lane",
      rect: { left: 400, top: 200, right: 800, bottom: 280 },
      discs: [{ place: { zone: "lane", index: 0 }, centre: { x: 385, y: 240 } }],
      end: null,
    };
    expect(dropPlace({ x: 370, y: 240 }, diameter, [], [lane, bench])).toEqual({ zone: "bench", index: 2 });
  });

  it("the end slot is a place of its own: a drop on it is the end, not the player before it", () => {
    // Sixty-eight px discs reach the last player too, so the end slot must be in the nearest search.
    expect(dropPlace({ x: 152, y: 240 }, 68, [], [bench])).toEqual({ zone: "bench", index: 2 });
  });
});

describe("undo, announcements and guards", () => {
  const names = new Map<number, string>([
    [1, "Dario Velasquez"],
    [2, "Pell Ostrander"],
    [6, "Ben Harlow"],
    [7, "Ilse Brannock"],
    [9, "Sami Kowal"],
  ]);
  const start = startBoard(base());

  it("says what it undid, in plain words", () => {
    const moved = stepMove(zones, names, start, mv(1, ["floor", 0], ["floor", 3])).state;
    expect(stepUndo(moved).message).toBe("Undone. Dario Velasquez is back on the top.");
    const toBench = stepMove(zones, names, start, mv(1, ["floor", 0], ["bench", 1])).state;
    expect(stepUndo(toBench).message).toBe("Undone. Dario Velasquez is back on the top.");
    const swapped = stepMove(zones, names, start, mv(6, ["bench", 0], ["floor", 1])).state;
    expect(stepUndo(swapped).message).toBe("Undone. Ben Harlow and Pell Ostrander changed places back.");
  });

  it("says what an undone add and an undone replacement were", () => {
    const added = stepAdd(zones, names, start, 9, { zone: "bench", index: 0 }).state;
    expect(stepUndo(added).message).toBe("Undone. Sami Kowal is off the board.");
    const replaced = stepReplace(zones, start, { floor: [9, null, null, null, null], bench: [], lane: [] }).state;
    expect(stepUndo(replaced).message).toBe("Undone. The board is as it was before.");
  });

  it("counts every announcement, so the same message said twice is two announcements", () => {
    const first = stepAdd(zones, names, start, 1, { zone: "bench", index: 0 }).state;
    const second = stepAdd(zones, names, first, 1, { zone: "bench", index: 0 }).state;
    expect(second.message).toBe(first.message);
    expect(second.serial).toBe(first.serial + 1);
    expect(stepUndo(stepUndo(second)).serial).toBeGreaterThan(second.serial);
  });

  it("gives the guard the player the move would change places with", () => {
    const seen: (number | null)[] = [];
    const guard = (move: Move, occupant: number | null): string | null => {
      seen.push(occupant);
      return occupant === 2 ? "Pell Ostrander is resting." : null;
    };
    const refused = stepMove(zones, names, start, mv(1, ["floor", 0], ["floor", 1]), guard);
    expect(refused.ok).toBe(false);
    expect(refused.state.message).toBe("Pell Ostrander is resting.");
    expect(seen).toEqual([2]);
    expect(stepMove(zones, names, start, mv(1, ["floor", 0], ["bench", 0]), guard).ok).toBe(true);
    expect(seen).toEqual([2, null]);
  });
});

describe("places on a table with more than one court", () => {
  const home: Zone = { id: "home", kind: "spots", label: "Home", phrase: "Home", places: 5 };
  const away: Zone = { id: "away", kind: "spots", label: "Boston", phrase: "Boston", places: 5 };
  const lane: Zone = { id: "lane", kind: "tray", label: "Trade lane", phrase: "the trade lane" };
  const trade: readonly Zone[] = [home, lane, away];
  const names = new Map<number, string>([[1, "Dario Velasquez"]]);

  it("names the zone inside a place's own label", () => {
    expect(emptyPlaceLabel(home, 4, true, null)).toBe("Home, right corner, empty");
    expect(emptyPlaceLabel(home, 4, true, "Dario Velasquez")).toBe("Put Dario Velasquez on the right corner of Home");
  });

  it("keeps the court name's capital letter inside a sentence", () => {
    const board: Placement = { home: [1, null, null, null, null], lane: [], away: [null, null, null, null, null] };
    const step = stepMove(trade, names, startBoard(board), mv(1, ["home", 0], ["away", 4]));
    expect(step.state.message).toBe("Dario Velasquez moved to the right corner of Boston.");
  });

  it("uses the trade lane's own phrase", () => {
    const board: Placement = { home: [1, null, null, null, null], lane: [], away: [null, null, null, null, null] };
    const step = stepMove(trade, names, startBoard(board), mv(1, ["home", 0], ["lane", 0]));
    expect(step.state.message).toBe("Dario Velasquez moved to the trade lane.");
  });

  it("leaves a single court's places unnamed by the court", () => {
    const floor: Zone = { id: "floor", kind: "spots", label: "Floor", phrase: "the floor", places: 5 };
    expect(emptyPlaceLabel(floor, 4, false, null)).toBe("Right corner, empty");
  });
});

describe("tag side", () => {
  it("hangs a tag from the middle of its disc, and from the court's right edge where the disc is near it", () => {
    const sides = FIVE_SPOTS.map((_, index) => tagSide(index));
    // A centred name that is too wide starts at the left edge by itself, so the left wing needs no side of its own.
    expect(sides).toEqual(["centre", "end", "centre", "centre", "end"]);
  });
});

describe("magnet stylesheet", () => {
  // Read from the source: Chromium on a desktop does not report -webkit-touch-callout back, so a browser test cannot see it.
  const css = readFileSync(new URL("../../components/board/board.module.css", import.meta.url), "utf8");

  it("a magnet has no touch callout, so a long press on a phone opens no text menu", () => {
    expect(css).toMatch(/\.magnet \{[^}]*-webkit-touch-callout: none;/);
  });

  it("a magnet's parts take no pointer, so the button under a touch is the one the drag follows", () => {
    expect(css).toMatch(/\.magnet > \* \{[^}]*pointer-events: none;/);
  });

  it("uses no !important, so each rule can be overridden in order", () => {
    expect(css).not.toContain("!important");
  });
});
