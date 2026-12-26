/**
 * Where a page gets its files and its answers. Pages take a source as a whole, so the test pages
 * can swap in sample numbers and the site's own source connects the real engine in one place.
 */
import {
  type DataLoaders,
  loadDraws,
  loadEraIndex,
  loadEraPlayers,
  loadEraSeason,
  loadField,
  loadFit,
  loadLeague,
  loadMeta,
  loadPlayers,
  loadSeason,
  loadSeasonIndex,
  loadSim,
  loadTeams,
  loadUnits,
} from "@/lib/data/load";
import { createEngine } from "@/lib/engine";
import type { Engine } from "@/lib/results/types";

export interface PageSource {
  readonly data: DataLoaders;
  readonly engine: Engine;
}

const liveData: DataLoaders = {
  loadMeta,
  loadPlayers,
  loadTeams,
  loadField,
  loadLeague,
  loadSim,
  loadUnits,
  loadEraIndex,
  loadEraSeason,
  loadEraPlayers,
  loadFit,
  loadDraws,
  loadSeasonIndex,
  loadSeason,
};

/** The site's own source: the real engine, over the same loaders the page's data comes from. */
export const liveSource: PageSource = {
  data: liveData,
  engine: createEngine(liveData),
};
