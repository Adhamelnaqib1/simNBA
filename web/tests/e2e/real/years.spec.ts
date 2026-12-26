import { type Page, expect, test } from "@playwright/test";

import type { PlayersFile, SeasonFile, TeamsFile } from "../../../lib/data/types";

import { REAL_DATA_SKIP, expectCleanText, realFile, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/**
 * Python values from `uv run python web/tests/e2e/real/reference.py` (run from the checkout root).
 * Game: simulate_games with sample_fives on both sides, 40,000 simulations, seed 42, Miami 2012-13
 * at home against Oklahoma City 2025-26. Season: simulate_seasons, 20,000 seasons, seed 42, Miami
 * 2012-13 in 2012-13. Rerun the script after a new export and copy its numbers here.
 */
const REFERENCE = {
  game: { homeWinShare: 0.4773, sims: 40_000 },
  season: {
    mean: 53.99415,
    sd: 7.158867106352256,
    sims: 20_000,
    lowBand: [36, 41],
    highBand: [66, 69],
  },
} as const;

/** The seasons the pages play: 2,000 games and 2,000 seasons, each with seed 42. */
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

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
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
    .getByRole("option", { name: new RegExp(`^${escapeRegExp(`${team.city} ${team.name}`)}`) })
    .click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByRole("heading", { level: 1, name: "Miami, 2012-13", exact: true })).toBeVisible({
    timeout: 5000,
  });
  await expectRoster(page, team.roster);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("one game, Miami 2012-13 at home against Oklahoma City 2025-26, is within simulation noise of Python", async ({
  page,
}) => {
  const watch = watchPage(page);
  await page.goto("/simulator/?h=1610612748&hy=2012-13&a=1610612760&ay=2025-26");
  await page.getByRole("button", { name: "Play 2,000 games", exact: true }).first().click();
  await expect(page.getByRole("button", { name: "New games", exact: true })).toBeVisible({ timeout: 20000 });
  const text = await page.locator("body").innerText();
  const shown = /Miami 2012-13 win chance\s+(\d+)%/.exec(text);
  if (shown === null) throw new Error("the simulator shows no win chance for Miami 2012-13");
  const share = Number(shown[1]) / 100;
  const python = REFERENCE.game.homeWinShare;
  expect(Math.abs(share - python)).toBeLessThanOrEqual(shareTolerance(python, PAGE_RUNS, REFERENCE.game.sims));
  expect(watch.problems()).toEqual([]);
});

test("one season, Miami 2012-13 in 2012-13, is within simulation noise of Python", async ({ page }) => {
  const watch = watchPage(page);
  await page.goto("/season/?t=1610612748&y=2012-13&in=2012-13");
  await page.getByRole("button", { name: "Play 2,000 seasons", exact: true }).click();
  await expect(page.getByText(/^Usually between \d+ and \d+ wins/).first()).toBeVisible({ timeout: 20000 });
  const text = await page.locator("body").innerText();
  const average = /the average, ([\d.]+) wins/.exec(text);
  const range = /Usually between (\d+) and (\d+) wins/.exec(text);
  if (average === null || range === null) throw new Error("the season page shows no average or range");
  const { mean, sd, sims, lowBand, highBand } = REFERENCE.season;
  const tolerance = SIGMAS * sd * Math.sqrt(1 / PAGE_RUNS + 1 / sims) + 0.05; // the average is shown to 0.1
  expect(Math.abs(Number(average[1]) - mean)).toBeLessThanOrEqual(tolerance);
  expect(Number(range[1])).toBeGreaterThanOrEqual(lowBand[0] ?? 0);
  expect(Number(range[1])).toBeLessThanOrEqual(lowBand[1] ?? 0);
  expect(Number(range[2])).toBeGreaterThanOrEqual(highBand[0] ?? 0);
  expect(Number(range[2])).toBeLessThanOrEqual(highBand[1] ?? 0);
  expect(watch.problems()).toEqual([]);
});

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
      ? "1 player on the other teams in 2026-27 has no rating and counts as average."
      : `${unrated} players on the other teams in 2026-27 have no rating and count as average.`;
  await expect(page.getByText(wording, { exact: true })).toBeVisible({ timeout: 20000 });
  expect(watch.problems()).toEqual([]);
});
