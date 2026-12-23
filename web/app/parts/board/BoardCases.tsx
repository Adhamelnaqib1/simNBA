"use client";

import { useState } from "react";

import { Court, MagnetTable, Tray, useBoard } from "@/components/board";
import { PickerDialog } from "@/components/ui/PickerDialog";
import type { Board, BoardPlayer, MoveGuard, Placement, Zone } from "@/components/board";

import styles from "./cases.module.css";

// Made-up players for the test page. Nothing here is a rating or a real player.
const PLAYERS: readonly BoardPlayer[] = [
  { id: 101, name: "Dario Velasquez", pos: "G", rated: true },
  { id: 102, name: "Pell Ostrander", pos: "F", rated: true },
  { id: 103, name: "Mateo Ñúñez-Ruiz", pos: "C-F", rated: true },
  { id: 104, name: "Ben Harlow", pos: "G-F", rated: true },
  { id: 105, name: "Ty Harlow", pos: "C", rated: true },
  { id: 106, name: "Thaddeus Montgomery-Okonkwo-Lindqvist III", pos: "F", rated: true },
  { id: 107, name: "Ilse Brannock", pos: null, rated: true },
  { id: 108, name: "Owen Pike", pos: "C", rated: true },
  { id: 111, name: "Lou Gittens", pos: "F", rated: true },
  { id: 112, name: "Hollis Rennick", pos: "C", rated: true },
  { id: 120, name: "Sami Kowal", pos: "G-F", rated: false },
  { id: 130, name: "Jaylen Williams", pos: "G-F", rated: true },
  { id: 131, name: "J. Williams", pos: "F", rated: true },
  { id: 140, name: "Pietro Vandenberghe-Ruiz", pos: "F", rated: true },
  // An 18-letter last name, to test that the longest names fit the top place.
  { id: 150, name: "Shai Gilgeous-Alexander", pos: "G", rated: true },
];

const FLOOR: Zone = { id: "floor", kind: "spots", label: "Floor", phrase: "the floor", places: 5 };
const BENCH: Zone = { id: "bench", kind: "tray", label: "Bench", phrase: "the bench" };
const HOME: Zone = { id: "home", kind: "spots", label: "Home", phrase: "Home", places: 5 };
const LANE: Zone = { id: "lane", kind: "tray", label: "Trade lane", phrase: "the trade lane" };
const AWAY: Zone = { id: "away", kind: "spots", label: "Boston", phrase: "Boston", places: 5 };

const TEAM_ZONES = [FLOOR, BENCH] as const;
const TRADE_ZONES = [HOME, LANE, AWAY] as const;

// One player is injured: the page refuses to move the player onto the floor, and says why.
const INJURED_ID = 107;
const refuseInjured: MoveGuard = (move) =>
  move.playerId === INJURED_ID && move.to.zone === FLOOR.id
    ? "Ilse Brannock is injured and stays on the bench."
    : null;

/**
 * Adds a chosen player to the end of one tray; a refusal shows the board's own reason. The second
 * button adds the chosen player and the next one in one handler, so both must count.
 */
function AddPlayer({ board, zone }: { board: Board; zone: Zone }) {
  const [playerId, setPlayerId] = useState(PLAYERS[0]?.id ?? 0);
  const selectId = `add-${zone.id}`;
  const at = () => ({ zone: zone.id, index: board.placement[zone.id]?.length ?? 0 });
  const next = PLAYERS[PLAYERS.findIndex((p) => p.id === playerId) + 1]?.id;
  return (
    <div className={styles.controls}>
      <label htmlFor={selectId}>Player to add</label>
      <select
        id={selectId}
        className={styles.select}
        value={playerId}
        onChange={(event) => setPlayerId(Number(event.target.value))}
      >
        {PLAYERS.map((player) => (
          <option key={player.id} value={player.id}>
            {player.name}
          </option>
        ))}
      </select>
      <button
        type="button"
        className={styles.button}
        onClick={() => board.add(playerId, { zone: zone.id, index: board.placement[zone.id]?.length ?? 0 })}
      >
        Add to {zone.label.toLowerCase()}
      </button>
      <button
        type="button"
        className={styles.button}
        onClick={() => {
          board.add(playerId, at());
          if (next !== undefined) board.add(next, { zone: zone.id, index: (board.placement[zone.id]?.length ?? 0) });
        }}
      >
        Add two to {zone.label.toLowerCase()}
      </button>
    </div>
  );
}

/** The message the board says, shown where the page puts it. */
function Message({ text }: { text: string }) {
  return <p className={styles.message}>{text}</p>;
}

function TeamCase({ start }: { start: Placement }) {
  const board = useBoard(TEAM_ZONES, start, PLAYERS);
  return (
    <section className={styles.case} aria-labelledby="case-team">
      <h2 id="case-team">Team builder board</h2>
      <p>Five on the floor, the bench below. Long name, same last name, unknown position and no rating.</p>
      <MagnetTable zones={TEAM_ZONES} players={PLAYERS} board={board} label="Team builder board" canMove={refuseInjured}>
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <div className={styles.controls}>
        <button
          type="button"
          className={styles.button}
          aria-disabled={!board.canUndo}
          onClick={() => {
            if (board.canUndo) board.undo();
          }}
        >
          Undo
        </button>
      </div>
      <Message text={board.message} />
      <AddPlayer board={board} zone={BENCH} />
    </section>
  );
}

// How long the late turn of the bench waits: long enough for a mouse to come to rest in mid-drag.
const LATER_MS = 250;

// The sample line-up that the replace button sets, in one undo step.
const LINE_UP: Placement = { floor: [null, null, 103, null, 101], bench: [104, 105] };

function EmptySpotsCase() {
  const start: Placement = { floor: [101, null, 103, null, null], bench: [104, 105] };
  const board = useBoard(TEAM_ZONES, start, PLAYERS);
  const [pressed, setPressed] = useState<string | null>(null);
  const turnBench = () =>
    board.replace({ ...board.placement, bench: [...(board.placement.bench ?? [])].reverse() }, "Bench turned round.");
  return (
    <section className={styles.case} aria-labelledby="case-empty">
      <h2 id="case-empty">Board with empty spots</h2>
      <MagnetTable
        zones={TEAM_ZONES}
        players={PLAYERS}
        board={board}
        label="Board with empty spots"
        onEmptyPress={(place) => setPressed(`${place.zone} ${place.index}`)}
      >
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <div className={styles.controls}>
        <button type="button" className={styles.button} onClick={() => board.replace(LINE_UP, "Sample line-up set.")}>
          Set sample line-up
        </button>
        <button
          type="button"
          className={styles.button}
          onClick={turnBench}
        >
          Turn the bench round
        </button>
        {/* Changes the board outside any event, as an answer from a worker or a server does. */}
        <button type="button" className={styles.button} onClick={() => setTimeout(turnBench, LATER_MS)}>
          Turn the bench round later
        </button>
        <button
          type="button"
          className={styles.button}
          aria-disabled={!board.canUndo}
          onClick={() => {
            if (board.canUndo) board.undo();
          }}
        >
          Undo
        </button>
      </div>
      <Message text={board.message} />
      {pressed === null ? null : <Message text={`Empty place pressed: ${pressed}.`} />}
    </section>
  );
}

function TradeCase() {
  const start: Placement = {
    home: [101, 102, null, null, null],
    lane: [108, 150],
    away: [111, 112, null, null, null],
  };
  const board = useBoard(TRADE_ZONES, start, PLAYERS);
  return (
    <section className={styles.case} aria-labelledby="case-trade">
      <h2 id="case-trade">Trade lab</h2>
      <p>Two small boards with the trade lane between. One player is on one board only.</p>
      <MagnetTable zones={TRADE_ZONES} players={PLAYERS} board={board} label="Trade lab">
        <div className={styles.trade}>
          <Court zone={HOME} showLabel />
          <Tray zone={LANE} emptyText="Nobody in the lane" />
          <Court zone={AWAY} showLabel />
        </div>
      </MagnetTable>
      <Message text={board.message} />
      <AddPlayer board={board} zone={LANE} />
    </section>
  );
}

// One player is resting on the swap board: nobody may change places with the player.
const RESTING_ID = 104;
const refuseResting: MoveGuard = (_move, occupant) =>
  occupant === RESTING_ID ? "Ben Harlow is resting, so nobody changes places with the player." : null;

function SwapCase() {
  const start: Placement = { floor: [101, 102, 103, 104, null], bench: [105, 106] };
  const board = useBoard(TEAM_ZONES, start, PLAYERS);
  return (
    <section className={styles.case} aria-labelledby="case-swap">
      <h2 id="case-swap">Player swap</h2>
      <p>One empty ring, with the two players beside it.</p>
      <MagnetTable zones={TEAM_ZONES} players={PLAYERS} board={board} label="Player swap" canMove={refuseResting}>
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <Message text={board.message} />
    </section>
  );
}

// The longest names the board must hold, one for each place in the order of the places. The first five
// are the longest last names of real players, shown with no numbers; the others are made up and longer.
const LONG_NAMES: readonly BoardPlayer[] = [
  { id: 201, name: "Shai Gilgeous-Alexander", pos: "G", rated: true },
  { id: 202, name: "Giannis Antetokounmpo", pos: "G-F", rated: true },
  { id: 203, name: "Nickeil Alexander-Walker", pos: "G", rated: true },
  { id: 204, name: "Kentavious Caldwell-Pope", pos: "G-F", rated: true },
  { id: 205, name: "Sandro Mamukelashvili", pos: "G", rated: true },
];
const LONGEST_NAMES: readonly BoardPlayer[] = [
  { id: 211, name: "Thaddeus Montgomery-Okonkwo-Lindqvist III", pos: "F", rated: true },
  { id: 212, name: "Maximilian Wolstenholme-Mountbatten-Wraxall", pos: "C-F", rated: true },
  { id: 213, name: "Bartholomew Featherstonehaugh-Cholmondeley Jr.", pos: "G-F", rated: true },
  { id: 214, name: "Emmanuel Oluwadamilola-Mbah-a-Moute-Wemba", pos: "C", rated: true },
  { id: 215, name: "Konstantinos Papadimitropoulos-Mamukelashvili", pos: "G", rated: true },
];
const NAME_SETS = { long: LONG_NAMES, longest: LONGEST_NAMES } as const;
const NAMES_FLOOR: Placement = { floor: [201, 202, 203, 204, 205] };
const LONGEST_FLOOR: Placement = { floor: [211, 212, 213, 214, 215] };
const NAME_ZONES = [FLOOR] as const;

function NamesCase() {
  const [set, setSet] = useState<keyof typeof NAME_SETS>("long");
  const [unrated, setUnrated] = useState<readonly number[]>([]);
  const board = useBoard(NAME_ZONES, NAMES_FLOOR);
  const players = NAME_SETS[set].map((player, index) => ({ ...player, rated: !unrated.includes(index) }));
  return (
    <section className={styles.case} aria-labelledby="case-names">
      <h2 id="case-names">Long names</h2>
      <p>The longest names on all five places, each with or without a rating.</p>
      <MagnetTable zones={NAME_ZONES} players={players} board={board} label="Long names">
        <Court zone={FLOOR} />
      </MagnetTable>
      <div className={styles.controls}>
        <button
          type="button"
          className={styles.button}
          onClick={() => {
            const next = set === "long" ? "longest" : "long";
            setSet(next);
            board.replace(next === "long" ? NAMES_FLOOR : LONGEST_FLOOR, "Names changed.");
          }}
        >
          {set === "long" ? "Show the longest names" : "Show real long names"}
        </button>
        {players.map((player, index) => (
          <label key={index}>
            <input
              type="checkbox"
              checked={!player.rated}
              onChange={() =>
                setUnrated(player.rated ? [...unrated, index] : unrated.filter((other) => other !== index))
              }
            />{" "}
            Place {index + 1} has no rating
          </label>
        ))}
      </div>
    </section>
  );
}

const NO_BENCH: Placement = { floor: [101, 102, 103, 104, 105], bench: [] };

function EmptyBenchCase() {
  const board = useBoard(TEAM_ZONES, NO_BENCH, PLAYERS);
  return (
    <section className={styles.case} aria-labelledby="case-no-bench">
      <h2 id="case-no-bench">Empty bench</h2>
      <p>Five on the floor and nobody on the bench.</p>
      <MagnetTable zones={TEAM_ZONES} players={PLAYERS} board={board} label="Empty bench">
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <Message text={board.message} />
    </section>
  );
}

// Thirteen on the bench, as a full team has: more than a tray shows at once, so it scrolls.
const BENCH_NAMES = [
  "Ada Quill", "Bruno Kessler", "Cass Obi", "Dev Anand", "Eli Strand", "Farah Idris", "Gus Moreau",
  "Hana Lind", "Ivo Petrak", "June Area", "Kofi Mensah", "Liam Dorsey", "Mina Okafor",
];
const BENCH_PLAYERS: readonly BoardPlayer[] = BENCH_NAMES.map((name, index) => ({
  id: 301 + index,
  name,
  pos: "F",
  rated: true,
}));
const FULL_BENCH: Placement = {
  floor: [101, 102, 103, 104, 105],
  bench: BENCH_PLAYERS.map((player) => player.id),
};

function FullBenchCase() {
  const board = useBoard(TEAM_ZONES, FULL_BENCH, [...PLAYERS, ...BENCH_PLAYERS]);
  return (
    <section className={styles.case} aria-labelledby="case-full-bench">
      <h2 id="case-full-bench">Full bench</h2>
      <p>Five on the floor and thirteen on the bench, more than the bench shows at once.</p>
      <MagnetTable zones={TEAM_ZONES} players={[...PLAYERS, ...BENCH_PLAYERS]} board={board} label="Full bench">
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <Message text={board.message} />
    </section>
  );
}

function DialogBoard() {
  const board = useBoard(TEAM_ZONES, NO_BENCH, PLAYERS);
  return (
    <>
      <MagnetTable zones={TEAM_ZONES} players={PLAYERS} board={board} label="Board in a dialog">
        <Court zone={FLOOR} />
        <Tray zone={BENCH} emptyText="Nobody on the bench" />
      </MagnetTable>
      <Message text={board.message} />
    </>
  );
}

function DialogCase() {
  const [open, setOpen] = useState(false);
  return (
    <section className={styles.case} aria-labelledby="case-dialog">
      <h2 id="case-dialog">Board in a dialog</h2>
      <p>The same board, opened in a dialog. A magnet lifted inside the dialog is drawn on top of it.</p>
      <div className={styles.controls}>
        <button type="button" className={styles.button} onClick={() => setOpen(true)}>
          Open the board in a dialog
        </button>
      </div>
      <PickerDialog heading="Lineup" isOpen={open} onOpenChange={setOpen}>
        <DialogBoard />
      </PickerDialog>
    </section>
  );
}

export function BoardCases() {
  return (
    <div className={styles.cases}>
      <TeamCase start={{ floor: [101, 102, 103, 104, 105], bench: [106, 107, 120, 140, 130, 131] }} />
      <EmptySpotsCase />
      <EmptyBenchCase />
      <FullBenchCase />
      <DialogCase />
      <TradeCase />
      <SwapCase />
      <NamesCase />
    </div>
  );
}
