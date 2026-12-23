import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

const FRAME = "/parts/frame/";

/** Counts the history writes the page makes, from before the page's own scripts run. */
const COUNT_WRITES = `
  window.__replaceCount = 0;
  const replace = history.replaceState.bind(history);
  history.replaceState = (...args) => {
    window.__replaceCount += 1;
    return replace(...args);
  };
`;

const region = (page: Page, name: string) => page.getByRole("region", { name, exact: true });

/** The history writes counted so far by COUNT_WRITES. */
const writeCount = (page: Page) =>
  page.evaluate(() => (window as Window & { __replaceCount?: number }).__replaceCount ?? 0);

test("a burst of changes writes the address once, after the changes stop", async ({ page }) => {
  await page.addInitScript(COUNT_WRITES);
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const before = await writeCount(page);

  // Eight changes in one synchronous run, well inside the 150 ms quiet time.
  await page.evaluate(() => {
    const button = [...document.querySelectorAll("button")].find((b) =>
      b.textContent?.includes("Change the first player's minutes by 6"),
    );
    for (let i = 0; i < 8; i += 1) button?.click();
  });
  await page.waitForTimeout(400);

  expect((await writeCount(page)) - before).toBe(1);
  expect(new URL(page.url()).search).toMatch(/[?&]t=\d+/);
});

test("Back from another page restores the state the address holds", async ({ page }) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  await page.getByRole("button", { name: "Add the next player", exact: true }).click();
  await expect.poll(() => new URL(page.url()).search).toMatch(/s=/);
  const addressWithPlayer = page.url();

  await page.getByRole("link", { name: "Answer hook test page", exact: true }).click();
  await expect(page).toHaveURL(/\/parts\/answers\/$/);
  await page.goBack();

  await expect(page).toHaveURL(addressWithPlayer);
  await expect(page.getByRole("list", { name: "Players on the team" }).getByRole("listitem")).toHaveCount(12);
});

test("a hostile link opens and names what was left out", async ({ page }) => {
  await page.goto(`${FRAME}?t=99999&s=1:300,abc:4`);
  const note = page.getByRole("region", { name: "Left out of the shared link", exact: true });
  await expect(note).toBeVisible();
  await expect(note.getByText("The team is not in the data, so it was left out.")).toBeVisible();
  // The team, the unknown player and the malformed player: three parts, three sentences.
  await expect(note.getByRole("listitem")).toHaveCount(3);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
});

test("the team answer shows loading, then keeps the old answer while the new one works", async ({
  page,
}) => {
  await page.goto(FRAME);
  const answer = region(page, "Team answer");
  await expect(answer.getByText("Working out the numbers")).toBeVisible();
  await expect(answer.getByText("Net rating")).toBeVisible();
  await expect(answer.getByText("Numbers updated")).toHaveCount(0);

  await page
    .getByRole("button", { name: "Change the first player's minutes by 6", exact: true })
    .click();
  await expect(answer.locator('[aria-busy="true"]')).toBeVisible();
  await expect(answer.getByText("Net rating")).toBeVisible();
  await expect(answer.getByText("Working out the new numbers")).toBeAttached();
  await expect(answer.getByText("Numbers updated")).toBeAttached();
});

test("a problem shows its sentence", async ({ page }) => {
  await page.goto(FRAME);
  await expect(
    region(page, "Answer with a problem").getByText(
      "Something is still missing: finish your choices to see the numbers.",
    ),
  ).toBeVisible();
});

test("a failing answer names the failure and offers Retry", async ({ page }) => {
  await page.goto(FRAME);
  const answer = region(page, "Answer that fails");
  await expect(answer.getByText("The numbers could not be worked out.")).toBeVisible();
  await expect(answer.getByRole("button", { name: "Retry", exact: true })).toBeVisible();
});

test("an answer before it is asked says what to do first", async ({ page }) => {
  await page.goto(FRAME);
  await expect(
    region(page, "Answer before it is asked").getByText("Choose a team to see the numbers."),
  ).toBeVisible();
});

test("data that fails at first shows Retry, and Retry loads it", async ({ page }) => {
  await page.goto(FRAME);
  const data = region(page, "Data that fails at first");
  await expect(data.getByText("The data did not load. Check your connection and try again.")).toBeVisible();
  await data.getByRole("button", { name: "Retry", exact: true }).click();
  await expect(data.getByText("Latest season in the sample: 2025-26.")).toBeVisible();
});

test("Copy link copies the address and says so", async ({ page, context, baseURL }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: baseURL });
  await page.goto(FRAME);
  await page.getByRole("button", { name: "Change the first player's minutes by 6", exact: true }).click();
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  await expect(page.getByRole("button", { name: "Link copied", exact: true })).toBeVisible();
  await expect(page.getByRole("status").filter({ hasText: "Link copied" })).toBeAttached();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(page.url());
});

test("the frame test page logs no hydration error", async ({ page }) => {
  const problems: string[] = [];
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(message.text());
  });
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  expect(problems.filter((text) => /hydrat/i.test(text))).toEqual([]);
});

for (const scheme of ["light", "dark"] as const) {
  test(`the frame test page passes axe in ${scheme}`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(FRAME);
    await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
    const results = await new AxeBuilder({ page }).analyze();
    expect(results.violations).toEqual([]);
  });
}

test("the frame test page has no sideways scroll at 320px", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  await expectNoSidewaysScroll(page);
});
