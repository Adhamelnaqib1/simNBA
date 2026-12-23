import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import AxeBuilder from "@axe-core/playwright";
import { type Page, expect, test } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

// The simulator test page shows sample numbers (the Halvard and Northfield fixture teams).
const SIMULATOR = "/parts/simulator/";
const PLAY_NAME = "Play 2,000 games";

test.describe("simulator page", () => {
  test("opens on the first-visit teams and waits for Play", async ({ page }) => {
    await page.goto(SIMULATOR);
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
    await expect(page.getByText("Press Play to see the games.")).toBeVisible();
    await expect(page.getByRole("button", { name: PLAY_NAME })).toBeEnabled();
  });

  test("Play shows who wins, with the range in words", async ({ page }) => {
    await page.goto(SIMULATOR);
    await page.getByRole("button", { name: PLAY_NAME }).click();
    await expect(page.getByRole("heading", { level: 2, name: "Halvard wins" })).toBeVisible();
    await expect(page.getByText(/if you play them all again\./)).toBeVisible();
    await expect(page.getByText("Seed 42: the same link gives the same games.")).toBeVisible();
  });

  test("keeps the page free of sideways scroll", async ({ page }) => {
    await page.goto(SIMULATOR);
    await page.getByRole("button", { name: PLAY_NAME }).click();
    await expect(page.getByRole("heading", { level: 2, name: "Halvard wins" })).toBeVisible();
    await expectNoSidewaysScroll(page);
  });

  for (const scheme of ["light", "dark"] as const) {
    test(`has no accessibility violations in ${scheme}`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(SIMULATOR);
      await page.getByRole("button", { name: PLAY_NAME }).click();
      await expect(page.getByRole("heading", { level: 2, name: "Halvard wins" })).toBeVisible();
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations).toEqual([]);
    });
  }
});

const HALVARD_ID = 4;
const NORTHFIELD_ID = 1;
const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));

/** Serves the fixture data files for the real route, which fetches them from /data/. Missing files answer 404. */
async function serveFixtureData(page: Page): Promise<void> {
  await page.route("**/data/**", async (route) => {
    const name = new URL(route.request().url()).pathname.replace(/^.*\/data\//, "");
    const file = `${FIXTURE_DIR}${name}`;
    if (!name.endsWith(".json") || !existsSync(file)) {
      await route.fulfill({ status: 404, body: "" });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: readFileSync(file, "utf8") });
  });
}

const playButton = (page: Page) => page.getByRole("button", { name: PLAY_NAME });
const resultHeading = (page: Page, text: string) => page.getByRole("heading", { level: 2, name: text });

test.describe("simulator page, controls and states", () => {
  test("the team picker disables the other side's team with its reason", async ({ page }) => {
    await page.goto(SIMULATOR);
    await page.getByRole("region", { name: "Northfield, away" }).getByRole("button", { name: "Change team" }).click();
    const dialog = page.getByRole("dialog", { name: "Choose the away team" });
    await expect(dialog).toBeVisible();
    await expect(dialog.getByText("already on the other side")).toBeVisible();
    await dialog.getByText("Cold River Foxes").click();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Cold River" })).toBeVisible();
  });

  test("swap home and away exchanges the two teams", async ({ page }) => {
    await page.goto(SIMULATOR);
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Northfield against Halvard" })).toBeVisible();
    await expect(page.getByText("Northfield plays at home.")).toBeVisible();
  });

  test("a change after a run dims the result until Play is pressed again", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard wins")).toBeVisible();
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(page.getByText("You changed something. Play again to see the new result.")).toBeVisible();
    await playButton(page).click();
    await expect(resultHeading(page, "Northfield wins")).toBeVisible();
    await expect(page.getByText("You changed something. Play again to see the new result.")).toHaveCount(0);
  });

  test("a bench and a floor player who change places swap their minutes, and say so", async ({ page }) => {
    await page.goto(SIMULATOR);
    await page.getByRole("button", { name: /^Pia Lindqvist, position/ }).click();
    await page.getByRole("button", { name: /^Put Pia Lindqvist on the top of Halvard, in place of Quincy Aldous/ }).click();
    await expect(page.getByText(/changed places, so their minutes swapped\./)).toBeVisible();
  });

  test("a player may not move across to the other team", async ({ page }) => {
    await page.goto(SIMULATOR);
    await page.getByRole("button", { name: /^Pia Lindqvist, position/ }).click();
    await page.getByRole("button", { name: /^Put Pia Lindqvist on the .* of Northfield/ }).first().click();
    await expect(page.getByText("Trades are made in the Trade lab.")).toBeVisible();
  });

  test("a broken shared link opens with what is valid and names what was left out", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=999999&a=${NORTHFIELD_ID}`);
    const note = page.getByRole("region", { name: "Left out of the shared link" });
    await expect(note.getByText("The home team is not in the data, so it was left out.")).toBeVisible();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
  });

  test("a shared link with both teams plays at once", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=${HALVARD_ID}&a=${NORTHFIELD_ID}`);
    await expect(resultHeading(page, "Halvard wins")).toBeVisible();
  });

  test("names the players with no rating, in one line", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard wins")).toBeVisible();
    await expect(page.getByText("No rating yet, counted as 0: Tobin Greaves and Marek Solheim.")).toBeVisible();
  });

  test("the keyboard alone gets from the top of the page to the result", async ({ page }) => {
    await page.goto(SIMULATOR);
    for (let i = 0; i < 60; i += 1) {
      await page.keyboard.press("Tab");
      const onPlay = await page.evaluate(() => document.activeElement?.textContent === "Play 2,000 games");
      if (onPlay) break;
    }
    await page.keyboard.press("Enter");
    await expect(resultHeading(page, "Halvard wins")).toBeVisible();
  });

  test("the bench tray holds more than fits and scrolls sideways by wheel", async ({ page }) => {
    await page.goto(SIMULATOR);
    const tray = page.locator('ul[data-tray="home-bench"]');
    const overflow = await tray.evaluate((el) => ({ scroll: el.scrollWidth, client: el.clientWidth }));
    expect(overflow.scroll).toBeGreaterThan(overflow.client);
    await tray.hover();
    await page.mouse.wheel(300, 0);
    await expect.poll(() => tray.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0);
  });
});

test.describe("simulator page on a phone", () => {
  test.skip(({ viewport }) => (viewport?.width ?? 0) > 500, "phone only");

  test("Play brings the result into view", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard wins")).toBeInViewport();
  });

  test("a shared link that plays by itself does not scroll the page", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=${HALVARD_ID}&a=${NORTHFIELD_ID}`);
    await expect(resultHeading(page, "Halvard wins")).toBeVisible();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
  });
});

test.describe("simulator page on the site", () => {
  test("shows that the numbers are not connected, and no figure", async ({ page }) => {
    await serveFixtureData(page);
    await page.goto("/simulator/");
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
    await playButton(page).click();
    await expect(page.getByText("The numbers are not connected yet.")).toBeVisible();
    await expect(page.getByRole("heading", { level: 2, name: /wins/ })).toHaveCount(0);
    await expect(page.locator("main").getByText(/\d+%/)).toHaveCount(0);
  });
});
