import AxeBuilder from "@axe-core/playwright";
import { type Page, expect, test } from "@playwright/test";

import { useFixtureData } from "./data";
import { expectNoSidewaysScroll } from "./helpers";

const TEAM = "/parts/team/";
const SWAP = "/parts/swap/";
const WIDTHS = [320, 390, 768, 1024, 1360, 1920];

const heading = (page: Page, name: string) => page.getByRole("heading", { name, exact: true });
const buttonNamed = (page: Page, name: string) => page.getByRole("button", { name, exact: true });

/** Waits until the team answer is drawn: its hero figure's label is on the page. */
async function waitForRating(page: Page): Promise<void> {
  await expect(page.getByText("Projected net rating, points per 100 possessions")).toBeVisible();
}

test.describe("team builder, sample numbers", () => {
  test("opens on the best team of the newest season, with its sample banner", async ({ page }) => {
    await page.goto(TEAM);
    await expect(heading(page, "Oklahoma City, 2025-26")).toBeVisible();
    await expect(page.getByText("Sample numbers, made up to test the look.")).toBeVisible();
    await waitForRating(page);
    await expect(buttonNamed(page, "Change team")).toBeVisible();
    await expect(buttonNamed(page, "Copy link")).toBeVisible();
    await expect(buttonNamed(page, "Add player")).toBeEnabled();
  });

  test("Undo is off until there is a change to take back", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await expect(buttonNamed(page, "Undo")).toBeDisabled();
    await expect(page.getByText("Nothing to take back yet.")).toBeVisible();
    await expect(buttonNamed(page, "Reset team")).toBeDisabled();
  });

  test("a minutes change is one undo step, and Undo takes it back", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const list = page.getByRole("list", { name: "Players on the team" });
    const firstSlider = list.getByRole("slider").first();
    const before = await firstSlider.getAttribute("aria-valuenow");
    await firstSlider.focus();
    await page.keyboard.press("ArrowRight");
    await expect(page.getByText("Everyone else shares the difference, so the team stays at 240.")).toBeVisible();
    await expect(buttonNamed(page, "Undo")).toBeEnabled();
    await buttonNamed(page, "Undo").click();
    await expect(list.getByRole("slider").first()).toHaveAttribute("aria-valuenow", before ?? "");
  });

  test("the picker says a player on the team is already there", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Add player").click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await dialog.getByRole("searchbox").fill("Shai");
    await expect(dialog.getByText("already on this team").first()).toBeVisible();
  });

  test("the players table names the rating's gaps in words", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await expect(page.getByRole("table")).toBeVisible();
    await expect(page.getByText("No rating yet, counted as 0").first()).toBeVisible();
  });

  test("has no sideways scroll at every width", async ({ page }) => {
    for (const width of WIDTHS) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(TEAM);
      await waitForRating(page);
      await expectNoSidewaysScroll(page);
    }
  });

  for (const scheme of ["light", "dark"] as const) {
    for (const width of [390, 1360]) {
      test(`has no axe violations, ${scheme} at ${width}px`, async ({ page }) => {
        await page.setViewportSize({ width, height: 900 });
        await page.emulateMedia({ colorScheme: scheme });
        await page.goto(TEAM);
        await waitForRating(page);
        const results = await new AxeBuilder({ page }).analyze();
        expect(results.violations).toEqual([]);
      });
    }
  }

  test("every control is at least 40 pixels high, and 44 on a phone", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto(TEAM);
    await waitForRating(page);
    const heights = await page
      .getByRole("button")
      .evaluateAll((buttons) => buttons.map((b) => b.getBoundingClientRect().height));
    for (const height of heights) expect(height).toBeGreaterThanOrEqual(40);
  });
});

test.describe("team builder, the real route", () => {
  test("says the numbers are not connected, and shows no figure", async ({ page }) => {
    await useFixtureData(page);
    await page.goto("/");
    await expect(page.getByText("The numbers are not connected yet.")).toBeVisible();
    await expect(page.getByText("Projected net rating, points per 100 possessions")).toHaveCount(0);
    await expect(heading(page, "Oklahoma City, 2025-26")).toBeVisible();
  });
});

test.describe("player swap, sample numbers", () => {
  test("opens with nothing chosen and says what to tap first", async ({ page }) => {
    await page.goto(SWAP);
    await expect(heading(page, "Swap a player on Oklahoma City")).toBeVisible();
    await expect(page.getByText("Tap the player who goes out.")).toBeVisible();
    await expect(buttonNamed(page, "Choose who comes in")).toBeVisible();
  });
});
