import AxeBuilder from "@axe-core/playwright";
import { type Page, expect, test } from "@playwright/test";

import { floorIds } from "../../../components/pages/team/rosterState";
import { loadTeamFiles, openingState } from "../../../components/pages/team/teamFiles";
import { expectNoSidewaysScroll } from "../helpers";
import { REAL_DATA_SKIP, expectCleanText, realEngine, realLoaders, signed, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/** The team builder's opening number, worked out from the real files through the engine. */
async function expectedOpeningNet(): Promise<string> {
  const loaders = realLoaders();
  const files = await loadTeamFiles({ data: loaders, engine: realEngine() });
  const start = openingState(files, { team: null, slots: [], floor: [] });
  if (start === undefined) throw new Error("the real export has no team to open");
  const answer = await realEngine().team(
    { team: start.team, slots: [...start.slots], floor: floorIds(start) },
    new AbortController().signal,
  );
  if (!answer.ok) throw new Error(`the engine gave a problem: ${JSON.stringify(answer.problem)}`);
  return signed(answer.value.ratings.net.point);
}

test("the team builder opens with the best team and the engine's own net rating", async ({
  page,
}) => {
  const expected = await expectedOpeningNet();
  const watch = watchPage(page);
  await page.goto("/");
  const net = page.getByText(expected, { exact: true }).first();
  await expect(net).toBeVisible({ timeout: 5000 });
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible();
  await expect(page.getByText("Built from play-by-play", { exact: false })).toBeVisible();
  await expectNoSidewaysScroll(page);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
  const files = watch.requests().filter((url) => url.includes("/data/"));
  expect(new Set(files).size, "a file asked for twice").toBe(files.length);
});

test("the team builder passes axe", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Projected net rating", { exact: false }).first()).toBeVisible({
    timeout: 5000,
  });
  const results = await new AxeBuilder({ page }).analyze();
  expect(results.violations).toEqual([]);
});

/** The net rating a hero figure shows, as the page writes it (the first signed number in it). */
function netOf(text: string): string {
  const match = /[+−]\d+\.\d/.exec(text);
  if (match === null) throw new Error(`no net rating in ${JSON.stringify(text)}`);
  return match[0];
}

/** The hero figure: the team's projected net rating and its interval. */
function heroFigure(page: Page) {
  return page.locator('[data-size="hero"]').first();
}

test("moving minutes changes the number, and Undo brings the old text back", async ({ page }) => {
  const expected = await expectedOpeningNet();
  await page.goto("/");
  await expect(heroFigure(page)).toContainText(expected, { timeout: 5000 });
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  const slider = page.getByRole("group", { name: "Minutes for Luguentz Dort" }).locator("input");
  await slider.focus();
  for (let step = 0; step < 20; step += 1) await slider.press("ArrowRight");
  await expect(heroFigure(page)).not.toContainText(expected, { timeout: 5000 });
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await expect(heroFigure(page)).toContainText(expected, { timeout: 5000 });
});

test("removing a player changes the number, and adding him back changes it again", async ({
  page,
}) => {
  const expected = await expectedOpeningNet();
  await page.goto("/");
  await expect(heroFigure(page)).toContainText(expected, { timeout: 5000 });
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  await page.getByRole("button", { name: "Remove Luguentz Dort", exact: true }).click();
  await expect(heroFigure(page)).not.toContainText(expected, { timeout: 5000 });
  const removed = await heroFigure(page).innerText();
  await page.getByRole("button", { name: "Done", exact: true }).click();
  await page.getByRole("button", { name: "Add player", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Luguentz Dort");
  await page.getByRole("option", { name: /^Luguentz Dort\b/ }).click();
  await expect(heroFigure(page)).not.toHaveText(removed, { timeout: 5000 });
  await expect(page.getByRole("button", { name: /^Luguentz Dort, position/ }).first()).toBeVisible();
});

test("the copied link opened in a new page shows the same number", async ({ page, context }) => {
  const expected = await expectedOpeningNet();
  await page.goto("/");
  await context.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: new URL(page.url()).origin,
  });
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  await page.getByRole("button", { name: "Remove Luguentz Dort", exact: true }).click();
  await page.getByRole("button", { name: "Done", exact: true }).click();
  await expect(heroFigure(page)).not.toContainText(expected, { timeout: 5000 });
  const shown = netOf(await heroFigure(page).innerText());
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  expect(link).toContain("?");
  const second = await context.newPage();
  await second.goto(link);
  await expect(heroFigure(second)).toContainText(shown, { timeout: 5000 });
  await second.close();
});

/** The change region of the swap page, with every space removed (its labels run into the numbers). */
async function changeText(page: Page): Promise<string> {
  const text = await page.getByRole("region", { name: "Change in net rating" }).innerText();
  return text.replace(/\s+/g, "");
}

test("a star swapped for a player from outside the roster lowers the net rating, and swapping back restores it", async ({
  page,
}) => {
  const expected = await expectedOpeningNet();
  const watch = watchPage(page);
  await page.goto("/swap/");
  await page.getByRole("button", { name: /^Shai Gilgeous-Alexander, position/ }).click();
  await page.getByRole("button", { name: "Choose who comes in", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Piatkowski");
  await page.getByRole("option", { name: /^Eric Piatkowski/ }).click();
  await expect(page.getByRole("region", { name: "Change in net rating" })).toContainText("−", {
    timeout: 5000,
  });
  const swapped = await changeText(page);
  expect(swapped).toContain(`BeforeLikelyat${expected}`);
  expect(swapped).toMatch(/−\d+\.\d/);
  // The swap is kept, so Eric is on the floor; he goes out again and the star comes back in.
  await page.getByRole("button", { name: "Keep this swap", exact: true }).click();
  await page.getByRole("button", { name: /^Eric Piatkowski, position/ }).click();
  await page.getByRole("button", { name: "Choose who comes in", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Shai Gilgeous");
  await page.getByRole("option", { name: /^Shai Gilgeous-Alexander/ }).click();
  await expect.poll(() => changeText(page), { timeout: 5000 }).toContain(`AfterLikelyat${expected}`);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});
