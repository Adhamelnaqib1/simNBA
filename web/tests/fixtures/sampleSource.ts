/**
 * SAMPLE SOURCE. The page source for the test pages: the data comes from the fixture files and the
 * answers from the sample engine. Only `*.parts.tsx` pages and tests may import it.
 *
 * The loaders are the real ones (createDataLoaders), so the real checks run on the fixtures. Only
 * the network is fake: a file without a fixture answers 404, as a missing file does on the site.
 */
import { DATA_BASE, type DataIo, createDataLoaders } from "@/lib/data/load";
import type { PageSource } from "@/lib/results/source";
import { type SampleOptions, sampleEngineWith } from "@/tests/fixtures/sampleEngine";
import eraIndex from "./data/eras/index.json";
import eraPlayers from "./data/eras/players.json";
import era1995 from "./data/eras/1995-96.json";
import era2010 from "./data/eras/2010-11.json";
import era2023 from "./data/eras/2023-24.json";
import field from "./data/field.json";
import fit from "./data/fit.json";
import league from "./data/league.json";
import meta from "./data/meta.json";
import players from "./data/players.json";
import seasonIndex from "./data/seasons/index.json";
import season2012 from "./data/seasons/2012-13.json";
import season2025 from "./data/seasons/2025-26.json";
import sim from "./data/sim.json";
import teams from "./data/teams.json";
import units from "./data/units.json";

export interface SampleSourceOptions extends SampleOptions {
  /** The first request of all fails like a dead network; later requests work, so Retry can be tested. */
  dataFails?: boolean;
  /** Milliseconds each file waits before it answers. */
  dataDelayMs?: number;
}

/** The fixture files by the path the loaders ask for, under DATA_BASE. */
const FILES: ReadonlyMap<string, unknown> = new Map<string, unknown>([
  ["meta.json", meta],
  ["players.json", players],
  ["teams.json", teams],
  ["field.json", field],
  ["league.json", league],
  ["sim.json", sim],
  ["units.json", units],
  ["fit.json", fit],
  ["eras/index.json", eraIndex],
  ["eras/players.json", eraPlayers],
  ["eras/1995-96.json", era1995],
  ["eras/2010-11.json", era2010],
  ["eras/2023-24.json", era2023],
  ["seasons/index.json", seasonIndex],
  ["seasons/2025-26.json", season2025],
  ["seasons/2012-13.json", season2012],
]);

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** A fake network over the fixture files. The very first request can fail when asked to. */
function fixtureIo(options: SampleSourceOptions): DataIo {
  let failed = false;
  return {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      if (options.dataFails === true && !failed) {
        failed = true;
        throw new TypeError("Failed to fetch");
      }
      if (options.dataDelayMs !== undefined && options.dataDelayMs > 0) {
        await wait(options.dataDelayMs);
      }
      const body = FILES.get(file);
      if (body === undefined) return new Response(null, { status: 404 });
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    },
  };
}

/** The sample page source: fixture data through the real loaders, and the sample engine. */
export function sampleSource(options: SampleSourceOptions = {}): PageSource {
  return {
    data: createDataLoaders(fixtureIo(options)),
    engine: sampleEngineWith({ delayMs: options.delayMs, fail: options.fail }),
  };
}
