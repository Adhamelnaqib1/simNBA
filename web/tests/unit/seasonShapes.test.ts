/**
 * Season files of shapes the real data does not have yet on the site test run: a 29-team season
 * with 15 and 14 teams a conference (1996-97), a 50-game season, and the names a franchise had in
 * its own year. The numbers are made up; the loaders and the season engine are the site's own,
 * reading the files through a fake network, as season.test.ts does. The rosters are the fixture's,
 * so every player is known.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { DATA_BASE, type DataIo, type DataLoaders, createDataLoaders } from "@/lib/data/load";
import type { SeasonFile, SeasonIndex, SeasonTeam } from "@/lib/data/types";
import { createSeasonEngine } from "@/lib/engine/season";
import { type SeasonInput, type SeasonOutput, simulateSeason } from "@/lib/model/season";
import type { Outcome, SeasonAnswer } from "@/lib/results/types";
import type { SeasonState } from "@/lib/state/url";

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));

function fixtureJson<T>(file: string): T {
  return JSON.parse(readFileSync(`${FIXTURE_DIR}${file}`, "utf8")) as T;
}

const FIXTURE_SEASON = fixtureJson<SeasonFile>("seasons/2012-13.json");
const FIXTURE_INDEX = fixtureJson<SeasonIndex>("seasons/index.json");
const VANCOUVER_ID = 1610612763; // the Vancouver Grizzlies of 1996-97, the Memphis Grizzlies since 2001-02

const inline = (input: SeasonInput): Promise<SeasonOutput> => Promise.resolve(simulateSeason(input));

/** The site's loaders over the fixture files, with the files in `replaced` read instead. */
function loadersWith(replaced: Readonly<Record<string, unknown>>): DataLoaders {
  const io: DataIo = {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      const body = replaced[file];
      if (body !== undefined) {
        return new Response(JSON.stringify(body), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      const path = `${FIXTURE_DIR}${file}`;
      if (!existsSync(path)) return new Response(null, { status: 404 });
      return new Response(new Uint8Array(readFileSync(path)), { status: 200 });
    },
  };
  return createDataLoaders(io);
}

interface MadeUpTeam {
  readonly id: number;
  readonly city: string;
  readonly name: string;
  readonly conf: "East" | "West";
}

/** The roster of the i-th made-up team: the fixture's rosters, in turn, each with 240 minutes. */
function rosterFor(i: number): SeasonTeam["roster"] {
  const base = FIXTURE_SEASON.teams[i % FIXTURE_SEASON.teams.length];
  if (base === undefined) throw new Error("the fixture has no team to copy a roster from");
  return base.roster.map((slot) => ({ ...slot }));
}

/**
 * A season file of made-up teams: every pair of teams meets `roundsPerPair` times, home sides
 * alternating; each record is the games played, split evenly.
 */
function seasonDoc(season: string, teams: readonly MadeUpTeam[], roundsPerPair: number): SeasonFile {
  const gamesPerTeam = (teams.length - 1) * roundsPerPair;
  const rows: SeasonTeam[] = teams.map((team, i) => ({
    id: team.id,
    abbr: `M${String(i).padStart(2, "0")}`,
    city: team.city,
    name: team.name,
    pace: 100,
    roster: rosterFor(i),
    conf: team.conf,
    record: { w: gamesPerTeam / 2, l: gamesPerTeam / 2 },
  }));
  const games: [number, number][] = [];
  for (let a = 0; a < teams.length; a += 1) {
    for (let b = a + 1; b < teams.length; b += 1) {
      for (let round = 0; round < roundsPerPair; round += 1) {
        games.push(round % 2 === 0 ? [a, b] : [b, a]);
      }
    }
  }
  return { season, teams: rows, games };
}

/** Plays the season `season` (built team `team`, replacing `replaces`) through the site's engine. */
async function playSeason(
  season: string,
  doc: SeasonFile,
  team: number,
  replaces: number,
): Promise<SeasonAnswer> {
  const replaced = {
    [`seasons/${season}.json`]: doc,
    "seasons/index.json": { ...FIXTURE_INDEX, seasons: ["2012-13", season] },
  };
  const built = doc.teams.find((entry) => entry.id === team);
  if (built === undefined) throw new Error(`team ${team} is not in the made-up season`);
  const state: SeasonState = {
    team,
    season,
    slots: built.roster.map((slot) => ({ ...slot })),
    floor: [],
    in: season,
    replaces,
    seed: 42,
  };
  const outcome: Outcome<SeasonAnswer> = await createSeasonEngine(loadersWith(replaced), inline).season(
    state,
    new AbortController().signal,
  );
  if (!outcome.ok) throw new Error(`expected an answer, got ${JSON.stringify(outcome.problem)}`);
  return outcome.value;
}

/** Twenty-nine made-up teams: 15 in the East (ids 9000 to 9014), 14 in the West (9015 to 9028). */
const TWENTY_NINE: readonly MadeUpTeam[] = Array.from({ length: 29 }, (_, i) => ({
  id: 9000 + i,
  city: `City ${i}`,
  name: `Team ${i}`,
  conf: i < 15 ? "East" : "West",
}));

/** Eleven made-up teams, five meetings a pair: 50 games a team. */
const ELEVEN: readonly MadeUpTeam[] = TWENTY_NINE.slice(0, 11).map((team, i) => ({
  ...team,
  conf: i < 6 ? "East" : "West",
}));

describe("a 29-team season with 15 and 14 teams a conference", () => {
  it("loads, plays and gives a row for every team, with the conferences kept", async () => {
    const doc = seasonDoc("1996-97", TWENTY_NINE, 1);
    expect(doc.teams.filter((t) => t.conf === "East")).toHaveLength(15);
    expect(doc.teams.filter((t) => t.conf === "West")).toHaveLength(14);
    // A West team built in place of an East team: its row keeps the East conference it replaces.
    const answer = await playSeason("1996-97", doc, 9015, 9003);
    expect(answer.table).toHaveLength(29);
    expect(answer.table.filter((row) => row.conf === "East")).toHaveLength(15);
    expect(answer.table.filter((row) => row.conf === "West")).toHaveLength(14);
    expect(answer.games).toBe(28);
    for (const row of answer.table) {
      expect(row.wins.lo).toBeLessThanOrEqual(row.wins.point);
      expect(row.wins.point).toBeLessThanOrEqual(row.wins.hi);
    }
    // Every game has one winner, so the teams' wins add to the 406 games of the season.
    const total = answer.table.reduce((sum, row) => sum + row.wins.point, 0);
    expect(total).toBeCloseTo(406, 6);
  });
});

describe("a 50-game season", () => {
  it("plays 50 games for the built team and every game has one winner", async () => {
    const doc = seasonDoc("1998-99", ELEVEN, 5);
    expect(doc.games).toHaveLength(275);
    const answer = await playSeason("1998-99", doc, 9005, 9002);
    expect(answer.table).toHaveLength(11);
    expect(answer.games).toBe(50);
    const builtRow = answer.table.find((row) => row.built);
    expect(builtRow?.record).toEqual({ w: 25, l: 25 });
    const total = answer.table.reduce((sum, row) => sum + row.wins.point, 0);
    expect(total).toBeCloseTo(275, 6);
  });
});

describe("the name of a franchise in its own year", () => {
  it("is the city and name in that season's file, so Vancouver and Memphis differ by year", async () => {
    const early = seasonDoc(
      "1996-97",
      [{ id: VANCOUVER_ID, city: "Vancouver", name: "Grizzlies", conf: "West" }, ...TWENTY_NINE.slice(0, 2)],
      1,
    );
    const now = seasonDoc(
      "2025-26",
      [{ id: VANCOUVER_ID, city: "Memphis", name: "Grizzlies", conf: "West" }, ...TWENTY_NINE.slice(0, 2)],
      1,
    );
    const loaders = loadersWith({
      "seasons/1996-97.json": early,
      "seasons/2025-26.json": now,
      "seasons/index.json": { ...FIXTURE_INDEX, seasons: ["2025-26", "1996-97"] },
    });
    const labels = async (season: string): Promise<string | undefined> => {
      const file = await loaders.loadSeason(season);
      const team = file.teams.find((entry) => entry.id === VANCOUVER_ID);
      return team === undefined ? undefined : `${team.city} ${team.name}`;
    };
    expect(await labels("1996-97")).toBe("Vancouver Grizzlies");
    expect(await labels("2025-26")).toBe("Memphis Grizzlies");
  });
});
