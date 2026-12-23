import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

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
