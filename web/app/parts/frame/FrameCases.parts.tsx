"use client";

import Link from "next/link";
import { type ReactNode, useEffect, useRef, useState } from "react";

import {
  Answer,
  Columns,
  PageHead,
  Panel,
  SampleBanner,
  ShareButton,
  WithData,
} from "@/components/pages/frame";
import { Button } from "@/components/ui/Button";
import { type DroppedItem, DroppedNote } from "@/components/ui/DroppedNote";
import { plain, signed } from "@/components/ui/format";
import { useAnswer } from "@/lib/results/useAnswer";
import { addSlot, setMinutes, totalMinutes } from "@/lib/state/minutes";
import { type KnownIds, type TeamState, decodeTeam, encodeTeam } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";
import { sampleSource } from "@/tests/fixtures/sampleSource";

// The cases of the shared frame's test page. Every number is a sample. Each source below is one
// kind of answer or data the pieces must draw: a slow one, a failing one, and a data load that
// fails once. This file is a *.parts.tsx file so it may import the sample wiring, and is not a page.

const quick = sampleSource();
const slow = sampleSource({ delayMs: 600 });
// Slower than the 1,000 ms a question must take before it is said to be working out.
const slower = sampleSource({ delayMs: 1400 });
const broken = sampleSource({ fail: true });
const firstFails = sampleSource({ dataFails: true });

/** What the page loads before it draws the tool: the ids the link is checked against, and names. */
interface Known {
  readonly ids: KnownIds;
  readonly names: ReadonlyMap<number, string>;
  readonly playerIds: readonly number[];
  readonly teams: readonly { readonly id: number; readonly roster: TeamState["slots"] }[];
  readonly defaultTeam: TeamState;
}

async function loadKnown(): Promise<Known> {
  const [players, teams, eraPlayers, eraIndex] = await Promise.all([
    quick.data.loadPlayers(),
    quick.data.loadTeams(),
    quick.data.loadEraPlayers(),
    quick.data.loadEraIndex(),
  ]);
  const first = teams.teams[0];
  return {
    ids: {
      players: new Set(players.players.map((p) => p.id)),
      eraPlayers: new Set(eraPlayers.players.map((p) => p.id)),
      teams: new Set(teams.teams.map((t) => t.id)),
      seasons: new Set(eraIndex.seasons),
    },
    names: new Map(players.players.map((p) => [p.id, p.name])),
    playerIds: players.players.map((p) => p.id),
    teams: teams.teams.map((t) => ({ id: t.id, roster: [...t.roster] })),
    defaultTeam: { team: first?.id ?? null, season: null, slots: [...(first?.roster ?? [])], floor: [] },
  };
}

/** A link with no team and no players opens the first team's roster, not an empty tool. */
function startFor(initial: TeamState, known: Known): TeamState {
  return initial.team === null && initial.slots.length === 0 ? known.defaultTeam : initial;
}

function TeamForm({
  state,
  known,
  onFirst,
  onAddNext,
  onSwitch,
}: {
  readonly state: TeamState;
  readonly known: Known;
  readonly onFirst: () => void;
  readonly onAddNext: () => void;
  readonly onSwitch: () => void;
}) {
  return (
    <Panel label="Team">
      <p>Team minutes {plain(totalMinutes(state.slots))}</p>
      <ol aria-label="Players on the team">
        {state.slots.map((slot) => (
          <li key={slot.playerId}>
            {`${known.names.get(slot.playerId) ?? "A player"}: ${plain(slot.minutes)}`}
          </li>
        ))}
      </ol>
      <div>
        <Button variant="main" onPress={onFirst}>
          Change the first player&apos;s minutes by 6
        </Button>{" "}
        <Button onPress={onAddNext}>Add the next player</Button>{" "}
        <Button onPress={onSwitch}>Switch to the next team</Button>
      </div>
    </Panel>
  );
}

/** One answer panel for the team: which source answers, and whether it is asked at all. */
function TeamAnswerPanel({
  label,
  engine,
  state,
  names,
  askOn,
  extra,
}: {
  readonly label: string;
  readonly engine: typeof quick.engine;
  readonly state: TeamState;
  readonly names: ReadonlyMap<number, string>;
  readonly askOn: boolean;
  /** A control the test needs, shown above the answer in the same panel. */
  readonly extra?: ReactNode;
}) {
  const key = `team-${state.team}|${JSON.stringify(state)}`;
  const answer = useAnswer(askOn ? (signal) => engine.team(state, signal) : null, key);
  return (
    <Panel label={label}>
      {extra}
      <Answer
        state={answer}
        nameOf={(id) => names.get(id) ?? "A player"}
        idle={<p>Choose a team to see the numbers.</p>}
        minHeight={160}
        canKeep={(previousKey) => previousKey.startsWith(`team-${state.team}|`)}
      >
        {(value) => (
          <>
            <p>{`Net rating ${signed(value.ratings.net.point, 1)} per 100 possessions`}</p>
            <Button>Show the detail</Button>
          </>
        )}
      </Answer>
    </Panel>
  );
}

/**
 * The team and its answers. The state is kept here and written into the address after each change
 * the reader makes. The parent keys this by the link's epoch, so Back, Forward, or a link to this
 * page with other state starts it again.
 */
function FrameBody({
  start,
  known,
  write,
}: {
  readonly start: TeamState;
  readonly known: Known;
  readonly write: (state: TeamState) => void;
}) {
  const [state, setState] = useState<TeamState>(start);
  // Only a change the reader made is written; the first draw is not.
  const edited = useRef(false);
  useEffect(() => {
    if (edited.current) write(state);
  }, [state, write]);

  // The two panels that test a question's other paths: a problem that the button opens, and a
  // failure that the button lets work, so Retry then answers.
  const [gateOpen, setGateOpen] = useState(false);
  const failure = useRef({ failing: true });
  const failsOnce = {
    ...quick.engine,
    team: (gated: TeamState, signal: AbortSignal) =>
      failure.current.failing
        ? Promise.reject(new Error("sample failure"))
        : quick.engine.team(gated, signal),
  };

  function change(update: (prev: TeamState) => TeamState): void {
    edited.current = true;
    setState(update);
  }

  function changeFirst(): void {
    change((prev) => {
      const first = prev.slots[0];
      if (first === undefined) return prev;
      const minutes = first.minutes >= 42 ? first.minutes - 6 : first.minutes + 6;
      return { ...prev, slots: setMinutes(prev.slots, first.playerId, minutes).slots };
    });
  }

  function addNext(): void {
    change((prev) => {
      const next = known.playerIds.find((id) => !prev.slots.some((s) => s.playerId === id));
      if (next === undefined) return prev;
      return { ...prev, slots: addSlot(prev.slots, next, 12).slots };
    });
  }

  function switchTeam(): void {
    change((prev) => {
      const index = known.teams.findIndex((t) => t.id === prev.team);
      const next = known.teams[(index + 1) % known.teams.length];
      if (next === undefined || next.id === prev.team) return prev;
      return { team: next.id, season: null, slots: [...next.roster], floor: [] };
    });
  }

  const noTeam: TeamState = { team: null, season: null, slots: [], floor: [] };
  return (
    <Columns>
      <TeamForm
        state={state}
        known={known}
        onFirst={changeFirst}
        onAddNext={addNext}
        onSwitch={switchTeam}
      />
      <div style={{ display: "grid", gap: "var(--space-4)" }}>
        <TeamAnswerPanel
          label="Team answer"
          engine={slow.engine}
          state={state}
          names={known.names}
          askOn
        />
        <TeamAnswerPanel
          label="Slow answer"
          engine={slower.engine}
          state={state}
          names={known.names}
          askOn
        />
        <TeamAnswerPanel
          label="Answer with a problem"
          engine={quick.engine}
          state={noTeam}
          names={known.names}
          askOn
        />
        <TeamAnswerPanel
          label="Answer that fails"
          engine={broken.engine}
          state={state}
          names={known.names}
          askOn
        />
        <TeamAnswerPanel
          label="Answer after a problem"
          engine={quick.engine}
          state={gateOpen ? state : noTeam}
          names={known.names}
          askOn
          extra={
            <Button onPress={() => setGateOpen((open) => !open)}>
              {gateOpen ? "Shut the sample answer" : "Open the sample answer"}
            </Button>
          }
        />
        <TeamAnswerPanel
          label="Answer that fails once"
          engine={failsOnce}
          state={state}
          names={known.names}
          askOn
          extra={
            <Button
              onPress={() => {
                failure.current.failing = false;
              }}
            >
              Let the sample answer work
            </Button>
          }
        />
        <TeamAnswerPanel
          label="Answer before it is asked"
          engine={quick.engine}
          state={state}
          names={known.names}
          askOn={false}
        />
        <Panel label="Data that fails at first">
          {/* Two files in a chain (meta, then players): the very first request fails, and Retry loads both. */}
          <WithData load={() => firstFails.data.loadPlayers()} loadKey="players" minHeight={120}>
            {(players) => <p>{`${players.players.length} players in the sample.`}</p>}
          </WithData>
        </Panel>
      </div>
    </Columns>
  );
}

/** Reads the link once the data is in, and lists what it left out. */
function FrameLink({ known }: { readonly known: Known }) {
  const link = useLinkState(decodeTeam, encodeTeam, known.ids);
  const dropped: DroppedItem[] = link.dropped.map((d) => ({
    text: d.text,
    playerName: d.playerId === null ? undefined : known.names.get(d.playerId),
  }));
  return (
    <>
      <DroppedNote items={dropped} />
      <FrameBody
        key={link.epoch}
        start={startFor(link.initial, known)}
        known={known}
        write={link.write}
      />
    </>
  );
}

export function FrameCases() {
  return (
    <>
      <SampleBanner />
      <PageHead
        title="Shared frame test page"
        note="The pieces every tool page shares, drawn with sample numbers."
      >
        <ShareButton />
      </PageHead>
      <p style={{ display: "flex", flexWrap: "wrap", columnGap: "var(--space-3)", marginBlock: "16px" }}>
        <Link href="/parts/answers/">Answer hook test page</Link>
        <Link href="/parts/frame/">Start the frame again</Link>
      </p>
      <WithData load={loadKnown} loadKey="known" minHeight={240}>
        {(known) => <FrameLink known={known} />}
      </WithData>
    </>
  );
}
