import { type Page, expect, test } from "@playwright/test";

import { fitExample } from "../../../components/pages/eras/example";
import { fitLead, fitVerdict } from "../../../components/pages/eras/fitLogic";
import { cityName } from "../../../components/ui/teamCity";
import type { FieldFile, FitFile, Meta, PlayersFile, SeasonIndex, TeamsFile } from "../../../lib/data/types";

import { REAL_DATA_SKIP, expectCleanText, realFile, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/** The page text from the first result heading to the estimate line, which holds the numbers. */
async function fitNumbers(page: Page): Promise<string> {
  const text = await page.locator("body").innerText();
  const start = text.indexOf("On offence");
  const end = text.indexOf("This is an estimate.", start);
  if (start < 0 || end < 0) throw new Error("the system fit numbers are not shown");
  return text.slice(start, end);
}

/**
 * Chooses a player or a team from one of the fit page's pickers, by its visible name. A list that
 * stays open after a click proves nothing, so the wait is for the picker to show the chosen name.
 */
async function pick(page: Page, field: "Player" | "Team", name: RegExp, shown: string): Promise<void> {
  await page.getByRole("button", { name: new RegExp(`^${field}`) }).click();
  await page.getByRole("option", { name }).click();
  await expect(page.getByRole("button", { name: new RegExp(`^${field}`) }).filter({ hasText: shown })).toBeVisible();
}

test("the Era machine opens with its example and shows the numbers within 5 s, address bare", async ({
  page,
}) => {
  const watch = watchPage(page);
  await page.goto("/eras/");
  await expect(page.getByText("Michael Jordan").first()).toBeVisible();
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  await expect(page.getByText("Choose a player and two seasons.")).toHaveCount(0);
  await expect(page.getByText("Numbers updated")).toHaveCount(0);
  expect(new URL(page.url()).search).toBe("");
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("the Era machine shows points per game at the player's real minutes", async ({ page }) => {
  // Stephen Curry 2023-24 in the game logs: 74 games, 2,420 minutes, 1,956 points.
  await page.goto("/eras/?p=201939&from=2023-24&to=1995-96");
  await expect(page.getByText("Per game, at 32.7 minutes a game in both seasons", { exact: false })).toBeVisible();
  await expect(page.getByRole("row", { name: /^Points/ }).getByText("26.4", { exact: true })).toBeVisible();
  await expect(page.getByText(/per.?36/i)).toHaveCount(0);
});

test("system fit opens with its example and shows the numbers within 5 s, address bare", async ({
  page,
}) => {
  const fit = JSON.parse(realFile("fit.json")) as FitFile;
  const field = JSON.parse(realFile("field.json")) as FieldFile;
  const teams = JSON.parse(realFile("teams.json")) as TeamsFile;
  const example = fitExample(field, teams, new Set(fit.players.map((p) => p.playerId)));
  if (example === null) throw new Error("the real export has no fit example");
  const players = JSON.parse(realFile("players.json")) as PlayersFile;
  const name = players.players.find((p) => p.id === example.player)?.name ?? "";
  const team = teams.teams.find((t) => t.id === example.team);
  const city = team === undefined ? "" : cityName(team);
  const watch = watchPage(page);
  await page.goto("/fit/");
  await expect(
    page.getByRole("heading", { level: 2, name: `What team style would do to ${name}'s numbers on ${city}` }),
  ).toBeVisible({ timeout: 5000 });
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  await expect(page.getByText("Numbers updated")).toHaveCount(0);
  expect(new URL(page.url()).search).toBe("");
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("on a bare address with the fit file failing, system fit opens without an example", async ({
  page,
}) => {
  await page.route("**/data/fit.json", async (route) => {
    await route.fulfill({ status: 500, body: "" });
  });
  // The forced 500 is logged by the browser on purpose, so the page's own problems are not watched here.
  await page.goto("/fit/");
  await expect(page.getByRole("heading", { level: 1, name: "System fit" })).toBeVisible();
  await expect(page.getByText("Choose a player and a team to see the numbers.")).toBeVisible();
  await expect(page.getByText("What team style would do to", { exact: false })).toHaveCount(0);
  expect(new URL(page.url()).search).toBe("");
});

test("Back to a system fit link shows the link's own player and team, not the example", async ({
  page,
}) => {
  await page.goto("/fit/");
  await pick(page, "Player", /^LeBron James/, "LeBron James");
  await pick(page, "Team", /^Boston Celtics/, "Boston");
  const chosen = page.getByRole("heading", {
    level: 2,
    name: "What team style would do to LeBron James's numbers on Boston",
  });
  await expect(chosen).toBeVisible({ timeout: 5000 });
  await expect(page).toHaveURL(/p=2544/);
  await page.getByRole("navigation").getByRole("link", { name: "System fit" }).click();
  await expect.poll(() => new URL(page.url()).search).toBe("");
  await expect(chosen).toHaveCount(0);
  await page.goBack();
  await expect(page).toHaveURL(/p=2544/);
  await expect(chosen).toBeVisible({ timeout: 5000 });
});

test("system fit opens with the verdict its style test in meta.json gives", async ({ page }) => {
  // The words come from the same row the page reads, so a new export changes the expectation too.
  const meta = JSON.parse(realFile("meta.json")) as Meta;
  const watch = watchPage(page);
  await page.goto("/fit/");
  await expect(page.getByText(fitLead(meta.styleTest), { exact: true })).toBeVisible({
    timeout: 5000,
  });
  await expect(page.getByText(fitVerdict(meta.styleTest), { exact: true })).toBeVisible();
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a player change in system fit changes the numbers, and the tiers line names all four sources", async ({
  page,
}) => {
  await page.goto("/fit/");
  await pick(page, "Player", /^LeBron James/, "LeBron James");
  await pick(page, "Team", /^Atlanta Hawks/, "Atlanta");
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  const before = await fitNumbers(page);
  await expect(
    page.getByText("Built from box scores, shot zones, player tracking and play types.", {
      exact: false,
    }),
  ).toBeVisible();
  await pick(page, "Player", /^Chris Paul/, "Chris Paul");
  await expect.poll(() => fitNumbers(page), { timeout: 5000 }).not.toBe(before);
  await expectCleanText(page);
});

/** The era machine's result rows: from the Then/Moved header to the estimate line. */
async function eraNumbers(page: Page): Promise<string> {
  const text = await page.locator("body").innerText();
  const start = text.indexOf("Then");
  const end = text.indexOf("This is an estimate.", start);
  if (start < 0 || end < 0) throw new Error("the era machine's numbers are not shown");
  return text.slice(start, end);
}

/**
 * Chooses from an era machine picker; a list left open from an earlier choice is the last one.
 * The wait is for the picker to show the chosen season, since its list stays open after a click.
 */
async function pickEra(page: Page, field: RegExp, name: RegExp, shown: string): Promise<void> {
  await page.getByRole("button", { name: field }).click();
  await page.getByRole("option", { name }).last().click();
  await expect(page.getByRole("button", { name: field }).filter({ hasText: shown })).toBeVisible();
}

test("the era machine's numbers change when the season it moves to changes", async ({ page }) => {
  await page.goto("/eras/");
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("option", { name: /^Byron Scott/ }).click();
  await pickEra(page, /^Season played/, /^1990-91/, "1990-91");
  await pickEra(page, /^Move to/, /^1980-81/, "1980-81");
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  const first = await eraNumbers(page);
  await pickEra(page, /^Move to/, /^1995-96/, "1995-96");
  await expect.poll(() => eraNumbers(page), { timeout: 5000 }).not.toBe(first);
  await expectCleanText(page);
});

/** How many of the comparisons in meta.json each verdict has, counted from the file. */
function verdictCounts(tests: readonly { verdict: string }[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const test of tests) counts[test.verdict] = (counts[test.verdict] ?? 0) + 1;
  return counts;
}

/** How many times a whole word appears in a text. */
function countWord(text: string, word: string): number {
  return text.match(new RegExp(`\\b${word}\\b`, "g"))?.length ?? 0;
}

test("the testing page shows every comparison in meta.json with its baseline and the right count", async ({
  page,
}) => {
  const meta = JSON.parse(realFile("meta.json")) as Meta;
  const counts = verdictCounts(meta.tests);
  // The season simulator's test is one more comparison on the page, with the verdict of seasons/index.json.
  const seasonVerdict = (JSON.parse(realFile("seasons/index.json")) as SeasonIndex).test.verdict;
  const shown = { ...counts, [seasonVerdict]: (counts[seasonVerdict] ?? 0) + 1 };
  const summary = `${shown.beats ?? 0} wins, ${shown.ties ?? 0} ties, ${shown.loses ?? 0} losses.`;
  await page.goto("/tested/");
  await expect(page.getByText(summary, { exact: true })).toBeVisible({ timeout: 5000 });
  const text = await page.locator("body").innerText();
  // Each comparison is written with its verdict word, so the words count the comparisons.
  expect(countWord(text, "Beats")).toBe(shown.beats ?? 0);
  expect(countWord(text, "Ties")).toBe(shown.ties ?? 0);
  expect(countWord(text, "Loses")).toBe(shown.loses ?? 0);
  for (const test of meta.tests) {
    expect(text, `the baseline of ${test.key}`).toContain(test.baseline);
  }
  await expectCleanText(page);
});

test("the era machine and the testing page load neither draws.bin nor the simulator worker", async ({
  page,
}) => {
  for (const route of ["/eras/", "/tested/"]) {
    const watch = watchPage(page);
    await page.goto(route);
    await page.waitForLoadState("networkidle");
    const requests = watch.requests();
    expect(requests.filter((url) => url.includes("draws.bin")), `${route} asks for draws.bin`).toEqual([]);
    expect(requests.filter((url) => url.includes("worker")), `${route} starts the worker`).toEqual([]);
  }
});
