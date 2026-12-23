"use client";

import { useMemo } from "react";

import { WithData } from "@/components/pages/frame";
import { eraExample, opensWithExample } from "@/components/pages/eras/example";
import { type EraFiles, EraTool } from "@/components/pages/eras/EraTool";
import type { PageSource } from "@/lib/results/source";
import { decodeEra, encodeEra, type KnownIds } from "@/lib/state/url";
import { useLinkState } from "@/lib/state/useLinkState";

export interface EraPageProps {
  readonly source: PageSource;
}

/** Loads the three files the Era machine needs together, then draws the tool. */
async function loadEraFiles(source: PageSource): Promise<EraFiles> {
  const [meta, index, players] = await Promise.all([
    source.data.loadMeta(),
    source.data.loadEraIndex(),
    source.data.loadEraPlayers(),
  ]);
  return { meta, index, players };
}

/** The ids the address is checked against: the era players and the seasons. The rest stay empty. */
function knownFor(files: EraFiles): KnownIds {
  return {
    players: new Set(),
    eraPlayers: new Set(files.players.players.map((p) => p.id)),
    teams: new Set(),
    seasons: new Set(files.index.seasons),
  };
}

/** The address is read once the files are here, so the first read happens on the client. */
function EraRoute({ source, files }: { readonly source: PageSource; readonly files: EraFiles }) {
  const known = useMemo(() => knownFor(files), [files]);
  const example = useMemo(() => eraExample(files.players.players, files.index.seasons), [files]);
  const decode = (text: string, keys: KnownIds) => opensWithExample(decodeEra(text, keys), text, example);
  const link = useLinkState(decode, encodeEra, known);
  return (
    <EraTool
      key={link.epoch}
      source={source}
      files={files}
      initial={link.initial}
      dropped={link.dropped}
      write={link.write}
    />
  );
}

/** The Era machine page. Give it the site's source, or a test source with sample numbers. */
export function EraPage({ source }: EraPageProps) {
  return (
    <WithData load={() => loadEraFiles(source)} loadKey="eras" minHeight={480}>
      {(files) => <EraRoute source={source} files={files} />}
    </WithData>
  );
}
