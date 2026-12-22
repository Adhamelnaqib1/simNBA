"use client";

import { useState } from "react";

import { Court, MagnetTable, Tray, useBoard } from "@/components/board";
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

// One player is injured: the page refuses to move him onto the floor, and says why.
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

// The sample line-up that the replace button sets, in one undo step.
const LINE_UP: Placement = { floor: [null, null, 103, null, 101], bench: [104, 105] };

function EmptySpotsCase() {
  const start: Placement = { floor: [101, null, 103, null, null], bench: [104, 105] };
  const board = useBoard(TEAM_ZONES, start, PLAYERS);
  const [pressed, setPressed] = useState<string | null>(null);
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
    lane: [108],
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

// One player is resting on the swap board: nobody may change places with him.
const RESTING_ID = 104;
const refuseResting: MoveGuard = (_move, occupant) =>
  occupant === RESTING_ID ? "Ben Harlow is resting, so nobody changes places with him." : null;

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

export function BoardCases() {
  return (
    <div className={styles.cases}>
      <TeamCase start={{ floor: [101, 102, 103, 104, 105], bench: [106, 107, 120, 140, 130, 131] }} />
      <EmptySpotsCase />
      <TradeCase />
      <SwapCase />
    </div>
  );
}
