/**
 * The site's engine: every answer a page asks for, over one set of data loaders. A page's
 * loaders are shared by all six answers, so a file is asked for once per page, not once per
 * question.
 */
import type { DataLoaders } from "@/lib/data/load";
import { createErasEngine } from "@/lib/engine/eras";
import { createGamesEngine } from "@/lib/engine/games";
import { createSeasonEngine } from "@/lib/engine/season";
import { createTeamEngine } from "@/lib/engine/team";
import type { Engine } from "@/lib/results/types";

/** The engine over the given loaders. Each answer is worked out from the files they give. */
export function createEngine(data: DataLoaders): Engine {
  return {
    ...createTeamEngine(data),
    ...createErasEngine(data),
    ...createGamesEngine(data),
    ...createSeasonEngine(data),
  };
}
