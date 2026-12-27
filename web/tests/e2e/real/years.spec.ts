import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join, relative, sep } from "node:path";

import { type Page, expect, test } from "@playwright/test";

import type { PlayersFile, SeasonFile, TeamsFile } from "../../../lib/data/types";

import { REAL_DATA_DIR, REAL_DATA_SKIP, escapeRegExp, expectCleanText, nameStart, realFile, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/**
 * The Python reference: `uv run python web/tests/e2e/real/reference.py` (run from the checkout root)
 * writes reference.json beside this file, with the game pair, the season, the numbers and a sha256
 * of every file in the export. Nothing here is typed by hand: rerun the script after a new export.
 */
interface Reference {
  command: string;
  game: {
    home: { teamId: number; season: string };
    away: { teamId: number; season: string };
    homeWinShare: number;
    sims: number;
    seed: number;
  };
  /** One team in one season each: a recent season, a 1996-97 season (29 teams) and a 50-game season. */
  seasons: readonly {
    teamId: number;
    season: string;
    mean: number;
    sd: number;
    low: number;
    high: number;
    lowBand: readonly number[];
    highBand: readonly number[];
    sims: number;
    seed: number;
  }[];
  fingerprint: { algorithm: "sha256"; files: Record<string, string> };
}

const REFERENCE_FILE = fileURLToPath(new URL("./reference.json", import.meta.url));
if (!existsSync(REFERENCE_FILE)) throw new Error(`${REFERENCE_FILE} is missing: run reference.py`);
const REFERENCE = JSON.parse(readFileSync(REFERENCE_FILE, "utf8")) as Reference;

/** The runs the pages make: 2,000 games and 2,000 seasons, each with seed 42. */
const PAGE_RUNS = 2_000;
/** Each comparison allows 4 standard errors of both runs' counts together, plus the rounding of the page. */
const SIGMAS = 4;

const MIAMI = 1610612748;
const SEATTLE = 1610612760;
const NEW_JERSEY = 1610612751;
const OKLAHOMA_CITY = 1610612760;
const BOSTON = 1610612738;

function seasonFile(season: string): SeasonFile {
  return JSON.parse(realFile(`seasons/${season}.json`)) as SeasonFile;
}

function teamIn(season: string, id: number) {
  const team = seasonFile(season).teams.find((t) => t.id === id);
  if (team === undefined) throw new Error(`no team ${id} in ${season} in the real export`);
  return team;
}

function playersById(): Map<number, PlayersFile["players"][number]> {
  const players = JSON.parse(realFile("players.json")) as PlayersFile;
  return new Map(players.players.map((p) => [p.id, p] as const));
}

function nameOf(players: Map<number, { name: string }>, id: number): string {
  const player = players.get(id);
  if (player === undefined) throw new Error(`no player ${id} in the real export`);
  return player.name;
}

/** An ISO date in words, as the pages write it ("26 December 2026"), read without a local time zone. */
function dateWords(asOf: string): string {
  return new Date(`${asOf}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** Every player of a roster has his button on the team page, named by him and his position. */
async function expectRoster(page: Page, roster: readonly { playerId: number }[]): Promise<void> {
  const players = playersById();
  for (const slot of roster) {
    const name = nameOf(players, slot.playerId);
    await expect(
      page.getByRole("button", { name: new RegExp(`^${escapeRegExp(name)}, position`) }).first(),
      `${name} on the page`,
    ).toBeVisible();
  }
}

/** The combined noise of two runs of a share, as the page's share is compared with Python's. */
function shareTolerance(share: number, pageRuns: number, pythonRuns: number): number {
  const se = Math.sqrt((share * (1 - share)) * (1 / pageRuns + 1 / pythonRuns));
  return SIGMAS * se + 0.005; // the page shows whole percents: half a point of rounding
}

const PAST_TEAMS = [
  { id: MIAMI, season: "2012-13" },
  { id: SEATTLE, season: "2007-08" },
  { id: NEW_JERSEY, season: "2007-08" },
  { id: 1610612744, season: "2015-16" },
  { id: 1610612755, season: "2019-20" },
] as const;

for (const past of PAST_TEAMS) {
  test(`${past.season} team ${past.id} opens by link with its own city, year and roster`, async ({ page }) => {
    const team = teamIn(past.season, past.id);
    const watch = watchPage(page);
    await page.goto(`/?t=${past.id}&y=${past.season}`);
    await expect(
      page.getByRole("heading", { level: 1, name: `${team.city}, ${past.season}`, exact: true }),
    ).toBeVisible({ timeout: 5000 });
    await expectRoster(page, team.roster);
    await expectCleanText(page);
    expect(watch.problems()).toEqual([]);
  });
}

test("a 2026-27 team other than Oklahoma City opens with the date its rosters were read", async ({ page }) => {
  const teams = JSON.parse(realFile("teams.json")) as TeamsFile;
  const team = teams.teams.find((t) => t.id === BOSTON);
  if (team === undefined) throw new Error("Boston is not in teams.json");
  const watch = watchPage(page);
  await page.goto(`/?t=${BOSTON}&y=2026-27`);
  await expect(page.getByRole("heading", { level: 1, name: `${team.city}, 2026-27`, exact: true })).toBeVisible({
    timeout: 5000,
  });
  await expect(
    page.getByText(`Rosters of ${dateWords(teams.asOf)}, minutes so far this season.`, { exact: true }),
  ).toBeVisible();
  await expectRoster(page, team.roster);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a past team picked in the dialog keeps its year and shows its own roster", async ({ page }) => {
  const team = teamIn("2012-13", MIAMI);
  const watch = watchPage(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Change team", exact: true }).click();
  await page.getByRole("combobox", { name: "Season" }).selectOption("2012-13");
  await page
    .getByRole("option", { name: nameStart(`${team.city} ${team.name}`) })
    .click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByRole("heading", { level: 1, name: "Miami, 2012-13", exact: true })).toBeVisible({
    timeout: 5000,
  });
  await expectRoster(page, team.roster);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

/** The export files as the reference saw them: each file's sha256 must match, and no file may come or go. */
function exportProblems(): string[] {
  const onDisk = new Map<string, string>();
  for (const name of readdirSync(REAL_DATA_DIR, { recursive: true })) {
    const path = join(REAL_DATA_DIR, String(name));
    if (!statSync(path).isFile()) continue;
    const key = relative(REAL_DATA_DIR, path).split(sep).join("/");
    // Dotfiles (such as .DS_Store) are not part of the export, as in reference.py.
    if (key.split("/").some((part) => part.startsWith("."))) continue;
    onDisk.set(key, createHash("sha256").update(readFileSync(path)).digest("hex"));
  }
  const pinned = REFERENCE.fingerprint.files;
  const problems: string[] = [];
  for (const [name, digest] of Object.entries(pinned)) {
    const now = onDisk.get(name);
    if (now === undefined) problems.push(`${name} is gone`);
    else if (now !== digest) problems.push(`${name} changed`);
  }
  for (const name of onDisk.keys()) if (!(name in pinned)) problems.push(`${name} is new`);
  return problems;
}

test("the Python reference was computed from the export on disk", () => {
  expect(
    exportProblems(),
    "reference.json was made from another export. Rerun `uv run python web/tests/e2e/real/reference.py` and check the numbers",
  ).toEqual([]);
});

test("one game between two past teams, each from its own year, is within simulation noise of Python", async ({
  page,
}) => {
  const { home, away, homeWinShare, sims } = REFERENCE.game;
  const label = `${teamIn(home.season, home.teamId).city} ${home.season}`;
  const watch = watchPage(page);
  await page.goto(`/simulator/?h=${home.teamId}&hy=${home.season}&a=${away.teamId}&ay=${away.season}`);
  await page.getByRole("button", { name: "Play 2,000 games", exact: true }).first().click();
  await expect(page.getByRole("button", { name: "New games", exact: true })).toBeVisible({ timeout: 20000 });
  const text = await page.locator("body").innerText();
  const shown = new RegExp(`${escapeRegExp(label)} win chance\\s+(\\d+)%`).exec(text);
  if (shown === null) throw new Error(`the simulator shows no win chance for ${label}`);
  const share = Number(shown[1]) / 100;
  expect(Math.abs(share - homeWinShare)).toBeLessThanOrEqual(shareTolerance(homeWinShare, PAGE_RUNS, sims));
  expect(watch.problems()).toEqual([]);
});

for (const entry of REFERENCE.seasons) {
  test(`one season of team ${entry.teamId} in ${entry.season} is within simulation noise of Python`, async ({
    page,
  }) => {
    const { teamId, season, mean, sd, sims, lowBand, highBand } = entry;
    // The real record the page prints for this team comes from the season file, so a file of
    // another year fails here: each reference season names its own real record.
    const team = seasonFile(season).teams.find((t) => t.id === teamId);
    if (team === undefined || team.record === null) throw new Error(`team ${teamId} has no real record in ${season}`);
    const watch = watchPage(page);
    await page.goto(`/season/?t=${teamId}&y=${season}&in=${season}`);
    await page.getByRole("button", { name: "Play 2,000 seasons", exact: true }).click();
    await expect(page.getByText(/^Usually between \d+ and \d+ wins/).first()).toBeVisible({ timeout: 20000 });
    const text = await page.locator("body").innerText();
    expect(text).toContain(`${team.city} really won ${team.record.w} and lost ${team.record.l}.`);
    const average = /the average, ([\d.]+) wins/.exec(text);
    const range = /Usually between (\d+) and (\d+) wins/.exec(text);
    if (average === null || range === null) throw new Error("the season page shows no average or range");
    const tolerance = SIGMAS * sd * Math.sqrt(1 / PAGE_RUNS + 1 / sims) + 0.05; // the average is shown to 0.1
    expect(Math.abs(Number(average[1]) - mean)).toBeLessThanOrEqual(tolerance);
    expect(Number(range[1])).toBeGreaterThanOrEqual(lowBand[0] ?? 0);
    expect(Number(range[1])).toBeLessThanOrEqual(lowBand[1] ?? 0);
    expect(Number(range[2])).toBeGreaterThanOrEqual(highBand[0] ?? 0);
    expect(Number(range[2])).toBeLessThanOrEqual(highBand[1] ?? 0);
    expect(watch.problems()).toEqual([]);
  });
}

test("Seattle 2007-08 and Oklahoma City 2025-26 name both cities, in both orders", async ({ page }) => {
  const seattle = teamIn("2007-08", SEATTLE);
  const oklahoma = teamIn("2025-26", OKLAHOMA_CITY);
  const watch = watchPage(page);
  await page.goto(`/simulator/?h=${SEATTLE}&hy=2007-08&a=${OKLAHOMA_CITY}&ay=2025-26`);
  await expect(
    page.getByRole("heading", {
      level: 1,
      name: `${seattle.city} 2007-08 against ${oklahoma.city} 2025-26`,
      exact: true,
    }),
  ).toBeVisible({ timeout: 5000 });
  await page.goto(`/simulator/?h=${OKLAHOMA_CITY}&hy=2025-26&a=${SEATTLE}&ay=2007-08`);
  await expect(
    page.getByRole("heading", {
      level: 1,
      name: `${oklahoma.city} 2025-26 against ${seattle.city} 2007-08`,
      exact: true,
    }),
  ).toBeVisible({ timeout: 5000 });
  // Leaving the first page while its chunks still load aborts them (ERR_ABORTED): not an error of the page.
  expect(watch.problems().filter((problem) => !problem.includes("ERR_ABORTED"))).toEqual([]);
});

test("the season page for Oklahoma City in 2026-27 counts the unrated players of the other teams", async ({
  page,
}) => {
  const file = seasonFile("2026-27");
  const players = playersById();
  const others = new Set<number>();
  for (const team of file.teams) {
    if (team.id === OKLAHOMA_CITY) continue;
    for (const slot of team.roster) if (slot.minutes > 0) others.add(slot.playerId);
  }
  const unrated = [...others].filter((id) => (players.get(id)?.o ?? null) === null).length;
  const watch = watchPage(page);
  await page.goto(`/season/?t=${OKLAHOMA_CITY}&y=2026-27&in=2026-27`);
  await page.getByRole("button", { name: "Play 2,000 seasons", exact: true }).click();
  const wording =
    unrated === 1
      ? "1 player on the other teams in 2026-27 has no rating and is counted as 0, which is below the average player on the floor."
      : `${unrated} players on the other teams in 2026-27 have no rating and are counted as 0, which is below the average player on the floor.`;
  await expect(page.getByText(wording, { exact: true })).toBeVisible({ timeout: 20000 });
  expect(watch.problems()).toEqual([]);
});
