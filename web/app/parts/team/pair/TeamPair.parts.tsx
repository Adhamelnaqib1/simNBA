"use client";

// Test page only: two team editors on one page, to show they keep their own teams, history and ids.
// Sample numbers from the fixture files, as on the team builder's test page.

import { useCallback, useId, useMemo, useRef, useState } from "react";

import { SampleBanner, WithData } from "@/components/pages/frame";
import { Button } from "@/components/ui/Button";
import { TeamEditor, type TeamEditorHandle } from "@/components/pages/team/TeamEditor";
import {
  type Opening,
  type TeamFiles,
  loadOpening,
  loadTeamFiles,
} from "@/components/pages/team/teamFiles";
import type { PageSource } from "@/lib/results/source";
import type { TeamState } from "@/lib/state/url";
import { sampleTeams } from "../wholeTenths.parts";

import styles from "./TeamPair.parts.module.css";

const SOURCE: PageSource = sampleTeams();

/** The first team of each editor: the first team of the newest season, then team 2 for the second editor. */
const FIRST: TeamState = { team: null, season: null, slots: [], floor: [] };
const SECOND: TeamState = { team: 2, season: "2025-26", slots: [], floor: [] };

interface Pair {
  readonly files: TeamFiles;
  readonly seasons: readonly string[];
  readonly left: Opening;
  readonly right: Opening;
}

async function loadPair(): Promise<Pair> {
  const [files, index] = await Promise.all([loadTeamFiles(SOURCE), SOURCE.data.loadSeasonIndex()]);
  const loadTeams = async (season: string) => [...(await SOURCE.data.loadSeason(season)).teams];
  const [left, right] = await Promise.all([
    loadOpening(files, FIRST, loadTeams),
    loadOpening(files, SECOND, loadTeams),
  ]);
  if (left === undefined || right === undefined) throw new Error("the sample data has no team to open");
  return { files, seasons: index.seasons, left, right };
}

export function TeamPair() {
  const leftAdd = useId();
  const rightAdd = useId();
  // Each editor's buttons are the page's own, as a page that puts two editors together would have them.
  const left = useRef<TeamEditorHandle>(null);
  const right = useRef<TeamEditorHandle>(null);
  const loadTeams = useMemo(
    () => async (season: string) => [...(await SOURCE.data.loadSeason(season)).teams],
    [],
  );
  // One count per editor, so a test can see what the page is told. Each onChange is stable: a setter in a useCallback.
  const [homeChanges, setHomeChanges] = useState(0);
  const [awayChanges, setAwayChanges] = useState(0);
  const homeChanged = useCallback(() => setHomeChanges((n) => n + 1), []);
  const awayChanged = useCallback(() => setAwayChanges((n) => n + 1), []);
  return (
    <>
      <SampleBanner />
      <WithData load={loadPair} loadKey="team-pair" minHeight={640}>
        {(pair) => (
          <div className={styles.pair}>
            <div className={styles.editor}>
              <div className={styles.change}>
                <Button onPress={() => left.current?.changeTeam()}>Change team</Button>
                <p>
                  Changes: <output aria-label="Home team changes">{homeChanges}</output>
                </p>
              </div>
              <TeamEditor
                name="Home team"
                addId={leftAdd}
                handle={left}
                source={SOURCE}
                files={pair.files}
                seasons={pair.seasons}
                loadTeams={loadTeams}
                opening={pair.left}
                onChange={homeChanged}
              />
            </div>
            <div className={styles.editor}>
              <div className={styles.change}>
                <Button onPress={() => right.current?.changeTeam()}>Change team</Button>
                <p>
                  Changes: <output aria-label="Away team changes">{awayChanges}</output>
                </p>
              </div>
              <TeamEditor
                name="Away team"
                addId={rightAdd}
                handle={right}
                source={SOURCE}
                files={pair.files}
                seasons={pair.seasons}
                loadTeams={loadTeams}
                opening={pair.right}
                onChange={awayChanged}
              />
            </div>
          </div>
        )}
      </WithData>
    </>
  );
}
