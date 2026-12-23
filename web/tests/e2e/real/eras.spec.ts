import { type Page, expect, test } from "@playwright/test";

import { REAL_DATA_SKIP, expectCleanText, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/** The page text from the first result heading to the estimate line, which holds the numbers. */
async function fitNumbers(page: Page): Promise<string> {
  const text = await page.locator("body").innerText();
  const start = text.indexOf("On offence");
  const end = text.indexOf("This is an estimate.", start);
  if (start < 0 || end < 0) throw new Error("the system fit numbers are not shown");
  return text.slice(start, end);
}

/** Chooses a player or a team from one of the fit page's pickers, by its visible name. */
async function pick(page: Page, field: "Player" | "Team", name: RegExp): Promise<void> {
  await page.getByRole("button", { name: new RegExp(`^${field}`) }).click();
  await page.getByRole("option", { name }).click();
  await page.waitForTimeout(800);
}

test("system fit opens with its verdict that team style made predictions worse", async ({
  page,
}) => {
  const watch = watchPage(page);
  await page.goto("/fit/");
  await expect(page.getByText("made predictions worse than leaving it out", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  await expect(page.getByText("Worse by 0.107", { exact: false })).toBeVisible();
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a player change in system fit changes the numbers, and the tiers line names all four sources", async ({
  page,
}) => {
  await page.goto("/fit/");
  await pick(page, "Player", /^LeBron James/);
  await pick(page, "Team", /^Atlanta Hawks/);
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  const before = await fitNumbers(page);
  await expect(
    page.getByText("Built from box scores, shot zones, player tracking and play types.", {
      exact: false,
    }),
  ).toBeVisible();
  await pick(page, "Player", /^Chris Paul/);
  await expect.poll(() => fitNumbers(page), { timeout: 5000 }).not.toBe(before);
  await expectCleanText(page);
});
