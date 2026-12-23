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
  loadSim,
  loadTeams,
  loadUnits,
} from "@/lib/data/load";
import { notConnected } from "@/lib/results/notConnected";
import type { Engine } from "@/lib/results/types";

export interface PageSource {
  readonly data: DataLoaders;
  readonly engine: Engine;
}

/** The site's own source. The engine is `notConnected` until the maths is connected. */
export const liveSource: PageSource = {
  data: {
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
  },
  engine: notConnected,
};
