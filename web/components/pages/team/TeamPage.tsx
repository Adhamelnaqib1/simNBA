"use client";

import { useCallback, useId, useMemo, useRef, useState } from "react";

import { Answer, Panel, PageHead, ShareButton, WithData } from "@/components/pages/frame";
import Link from "next/link";
import { DroppedNote, type DroppedItem } from "@/components/ui/DroppedNote";
import { LoadState } from "@/components/ui/LoadState";
import { TestNote } from "@/components/ui/TestNote";
import sr from "@/components/ui/srOnly.module.css";
import { partialPbpLine } from "@/components/ui/words";
import { cityName } from "@/components/ui/teamCity";
import type { PageSource } from "@/lib/results/source";
import type { SeasonTeam } from "@/lib/data/types";
import { decodeTeam, encodeTeam, type TeamState } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";
import { type EditorView, answerPrefix, viewOf } from "@/components/pages/team/rosterState";
import { Button } from "@/components/ui/Button";
import { TeamEditor, type TeamEditorHandle } from "@/components/pages/team/TeamEditor";
import { TeamFigures } from "@/components/pages/team/TeamFigures";
import { type PlayLink, playLinkOf } from "@/components/pages/team/teamLinks";
import {
  type FileIndex,
  type Opening,
  type TeamFiles,
  indexFiles,
  knownIds,
  loadOpening,
  loadTeamFiles,
  nameOf,
} from "@/components/pages/team/teamFiles";
import { teamNote, teamTitle } from "@/components/pages/team/teamWords";

import styles from "./TeamPage.module.css";

export interface TeamPageProps {
  /** Where the files and the answers come from: the site's source, or the sample source on test pages. */
  readonly source: PageSource;
}

/** The files a team page reads before its address is looked at: the team files and every season. */
interface PageFiles {
  readonly files: TeamFiles;
  /** Every season with a season file, newest first. */
  readonly seasons: readonly string[];
}

/**
 * The links that play the built team in a simulator. Each is a real link that opens in a new tab;
 * the page shows them only for a full, valid team, when its numbers are ready.
 */
function PlayLinks({ links }: { readonly links: readonly PlayLink[] }) {
  return (
    <div className={styles.playLinks}>
      {links.map((link) => (
        <Link key={link.label} className={styles.playLink} href={link.href} target="_blank" rel="noopener">
          {link.label}
          <span className={sr.srOnly}> (opens in a new tab)</span>
        </Link>
      ))}
    </div>
  );
}

/** The team builder: the team editor with its rating beside it, and the players below. */
export function TeamPage({ source }: TeamPageProps) {
  return (
    <WithData load={() => loadPageFiles(source)} loadKey="team-files" minHeight={640}>
      {(page) => <TeamLink page={page} source={source} />}
    </WithData>
  );
}

async function loadPageFiles(source: PageSource): Promise<PageFiles> {
  const [files, index] = await Promise.all([loadTeamFiles(source), source.data.loadSeasonIndex()]);
  return { files, seasons: index.seasons };
}

/** The teams of one season, from its season file: what the editor's picker and openings read. */
function seasonTeamsOf(source: PageSource): (season: string) => Promise<SeasonTeam[]> {
  return async (season) => [...(await source.data.loadSeason(season)).teams];
}

/** Reads the address once the files are in, then loads the linked team's season and shows the team. */
function TeamLink({ page, source }: { readonly page: PageFiles; readonly source: PageSource }) {
  const { files, seasons } = page;
  const known = useMemo(() => knownIds(files, seasons), [files, seasons]);
  const index = useMemo(() => indexFiles(files), [files]);
  const link = useLinkState(decodeTeam, encodeTeam, known);
  const loadTeams = useMemo(() => seasonTeamsOf(source), [source]);
  return (
    <WithData
      load={() => loadOpening(files, link.initial, loadTeams)}
      loadKey={`opening-${link.epoch}`}
      minHeight={640}
    >
      {(opening) =>
        opening === undefined ? (
          <LoadState state="empty" title="No team to show" text="The data has no teams to build with." plain />
        ) : (
          <TeamBody
            key={link.epoch}
            page={page}
            source={source}
            loadTeams={loadTeams}
            opening={opening}
            dropped={[
              ...link.dropped.map((d) => ({
                text: d.text,
                playerName: d.playerId === null ? undefined : nameOf(index, d.playerId),
              })),
              ...opening.dropped.map((text) => ({ text })),
            ]}
            write={link.write}
          />
        )
      }
    </WithData>
  );
}

interface BodyProps {
  readonly page: PageFiles;
  readonly source: PageSource;
  readonly loadTeams: (season: string) => Promise<SeasonTeam[]>;
  readonly opening: Opening;
  readonly dropped: readonly DroppedItem[];
  readonly write: (state: TeamState) => void;
}

/** The page around one editor: the title and note, what the link left out, and the rating beside the court. */
function TeamBody({ page, source, loadTeams, opening, dropped, write }: BodyProps) {
  const { files, seasons } = page;
  const index: FileIndex = useMemo(() => indexFiles(files), [files]);
  const editor = useRef<TeamEditorHandle>(null);
  const addId = useId();
  const [view, setView] = useState<EditorView>(() => viewOf(opening.roster, opening.teams));
  // Written to the address once per change the reader made; `write` itself does not change.
  const onChange = useCallback(
    (next: EditorView): void => {
      setView(next);
      write(next.state);
    },
    [write],
  );

  const season = view.state.season;
  // The newest season that is over: the season in progress is the one the rosters are read for.
  const newestFull = seasons.find((s) => s !== files.teams.season);
  const title = view.team === undefined ? "Team builder" : teamTitle(cityName(view.team), season, view.real);
  // The note under the title is about minutes, so the one about 1996-97's missing play-by-play joins it.
  const note = [
    teamNote({ season, current: files.teams.season, newestFull, asOf: files.teams.asOf }),
    partialPbpLine([season]),
  ]
    .filter((line): line is string => line !== null)
    .join(" ");

  return (
    <>
      <PageHead
        title={title}
        note={note}
        main={
          <Button id={addId} variant="main" onPress={() => editor.current?.addPlayer()}>
            Add player
          </Button>
        }
      >
        <Button onPress={() => editor.current?.changeTeam()}>Change team</Button>
        <ShareButton />
      </PageHead>
      {dropped.length === 0 ? null : (
        <div className={styles.dropped}>
          <DroppedNote items={dropped} />
        </div>
      )}
      <TeamEditor
        name="Team"
        addId={addId}
        handle={editor}
        source={source}
        files={files}
        seasons={seasons}
        loadTeams={loadTeams}
        opening={opening}
        onChange={onChange}
        result={({ answer, view: current }) => (
          <div className={styles.result}>
            <Panel label="Projected rating" busy={answer.status === "working"}>
              <Answer
                state={answer}
                nameOf={(id) => nameOf(index, id)}
                idle={<p>Choose a team to see the numbers.</p>}
                minHeight={0}
                canKeep={(key) => key.startsWith(answerPrefix(current.state))}
              >
                {(value) =>
                  current.team === undefined ? null : (
                    <TeamFigures
                      answer={value}
                      team={current.team}
                      season={current.state.season}
                      field={files.field}
                      real={current.real}
                    />
                  )
                }
              </Answer>
              {answer.status === "ready" ? <PlayLinks links={playLinkOf(current.state)} /> : null}
            </Panel>
          </div>
        )}
        below={({ shown }) =>
          shown === null ? null : (
            <div className={styles.testNote}>
              <TestNote tiers={shown.tiers} ratingFrom={files.meta.ratings.trainSeasons[0]}>
                The range covers how sure the ratings are and how far past projections missed.
              </TestNote>
            </div>
          )
        }
      />
    </>
  );
}
