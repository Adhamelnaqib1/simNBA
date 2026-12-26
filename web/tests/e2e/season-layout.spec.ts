import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import AxeBuilder from "@axe-core/playwright";
import { type Page, expect, test } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

// The season simulator's test page shows sample numbers: 2025-26 and 2012-13, four fixture teams each.
const SEASON = "/parts/season/";
const PLAY_NAME = "Play 2,000 seasons";
const RESULT_HEADING = "Northfield Kestrels in 2025-26";
const SAMPLE_BUILT_NAME = /^(Northfield Kestrels|Bayport Lanterns|Cold River Foxes|Halvard Tides) in 2025-26$/;
const WIDTHS = [320, 390, 1100, 1360] as const;

const playButton = (page: Page) => page.getByRole("button", { name: PLAY_NAME });
const resultHeading = (page: Page) => page.getByRole("heading", { level: 2 }).filter({ hasText: " in 2025-26" });

/** Opens the page, plays the first season, and waits for its result. */
async function playFirst(page: Page, path = SEASON): Promise<void> {
  await page.goto(path);
  await playButton(page).click();
  await expect(resultHeading(page)).toBeVisible();
}

test.describe("season simulator page", () => {
  test("opens on the first visit's team and season, in words", async ({ page }) => {
    await page.goto(SEASON);
    await expect(page.getByRole("heading", { level: 1, name: "Season simulator" })).toBeVisible();
    await expect(page.getByRole("combobox", { name: "Plays in the season" })).toHaveValue("2025-26");
    await expect(page.getByRole("button", { name: "Takes the place of" })).toBeVisible();
    await expect(page.getByText("Press Play to see the seasons.")).toBeVisible();
    await expect(playButton(page)).toBeEnabled();
  });

  test("Play shows average wins, the usual range, the games and the replaced team's record", async ({ page }) => {
    await playFirst(page);
    await expect(resultHeading(page)).toHaveText(SAMPLE_BUILT_NAME);
    await expect(page.getByText(/^Usually between \d+ and \d+ wins if the season is played again\.$/)).toBeVisible();
    await expect(page.getByText("Plays 6 regular-season games.")).toBeVisible();
    await expect(page.getByText(/The season is not over, so .+ has no real record yet\./)).toBeVisible();
    await expect(page.getByText("Seed 42: the same choices give the same seasons.")).toBeVisible();
  });

  test("the chart switches to a table of the same seasons", async ({ page }) => {
    await playFirst(page);
    // The chart is the figure that holds the table switch; other figures on the page are the team's.
    const figure = page.locator("figure").filter({ has: page.getByRole("switch", { name: "Show as table" }) });
    // The switch's own input is visually hidden: its visible text is what a reader presses.
    await figure.getByText("Show as table").click();
    await expect(figure.getByRole("columnheader", { name: "Seasons" })).toBeVisible();
    await expect(figure.getByRole("cell", { name: "600" }).first()).toBeVisible();
  });

  test("the place in the conference and the standings say what they are", async ({ page }) => {
    await playFirst(page);
    await expect(page.getByText(/^Average place in the (East|West): \d\.\d, where 1 is first\.$/)).toBeVisible();
    await expect(page.getByText(/^Finishes first in .+ of seasons\.$/)).toBeVisible();
    await expect(page.getByText("No playoffs are played. In years with a play-in, the top eight is not a playoff place.")).toBeVisible();
    const east = page.getByRole("region", { name: "Eastern conference standings" });
    const west = page.getByRole("region", { name: "Western conference standings" });
    await expect(east.getByRole("columnheader", { name: "Average wins" })).toBeVisible();
    await expect(west.getByRole("columnheader", { name: "Real record" })).toBeVisible();
    // The built team is marked in words, not only by colour.
    await expect(page.getByText("Your team, in place of").first()).toBeVisible();
  });

  test("the test and the rating notes are on the result", async ({ page }) => {
    await playFirst(page);
    await expect(page.getByText(/^In tests, the season model's average miss was/)).toBeVisible();
    await expect(page.getByText(/real win totals were inside the model's 95% range\.$/)).toBeVisible();
    await expect(page.getByText("This test used the real minutes of each season, so it checks strength against wins. It is not a forecast made before the season.")).toBeVisible();
    await expect(page.getByText("Each player has one rating for all his years, so a young or old version of a player is not told apart.")).toBeVisible();
    await expect(page.getByText("Ratings come from play-by-play since 2007-08. Schedules and records come from game logs.")).toBeVisible();
  });

  test("a year chosen keeps the franchise when it played that year", async ({ page }) => {
    await playFirst(page);
    const takes = page.getByRole("button", { name: /Takes the place of/ });
    const before = await takes.textContent();
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(page.getByRole("combobox", { name: "Plays in the season" })).toHaveValue("2012-13");
    await expect(takes).toHaveText(before ?? "");
    await expect(page.getByText("Press Play to see the seasons.")).toBeVisible();
  });

  test("a result does not stay under another year", async ({ page }) => {
    await playFirst(page);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(resultHeading(page)).toHaveCount(0);
    await expect(page.getByText("Press Play to see the seasons.")).toBeVisible();
  });

  test("a year chosen while another loads: the late answer is ignored", async ({ page }) => {
    await page.goto(`${SEASON}?case=yearLate`);
    const year = page.getByRole("combobox", { name: "Plays in the season" });
    await year.selectOption("2012-13");
    await expect(page.getByText("Getting the teams of 2012-13.")).toBeVisible();
    await year.selectOption("2025-26");
    await expect(year).toHaveValue("2025-26");
    await page.waitForTimeout(1600);
    await expect(year).toHaveValue("2025-26");
    await expect(page.getByText("Getting the teams of 2012-13.")).toHaveCount(0);
    await expect(page.getByRole("button", { name: /Takes the place of/ })).toBeEnabled();
  });

  test("a year whose teams do not load offers Retry, and Retry loads them", async ({ page }) => {
    await page.goto(`${SEASON}?case=yearFails`);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(page.getByText("The teams of 2012-13 could not be read. Try again.")).toBeVisible();
    await page.getByRole("button", { name: "Retry" }).click();
    await expect(page.getByText("The teams of 2012-13 could not be read. Try again.")).toHaveCount(0);
    await expect(page.getByRole("button", { name: /Takes the place of/ })).toBeEnabled();
  });

  test("a failed Play says so, and Retry gives the result", async ({ page }) => {
    await page.goto(`${SEASON}?case=failed`);
    await playButton(page).click();
    await expect(page.getByText("The numbers could not be worked out.")).toBeVisible();
    await page.getByRole("button", { name: "Retry" }).click();
    await expect(resultHeading(page)).toBeVisible();
  });

  test("a problem with the built team is said in words", async ({ page }) => {
    await page.goto(`${SEASON}?case=problem`);
    await playButton(page).click();
    await expect(page.getByText("A team needs five players with minutes. This one has 3, so give another player minutes or add one.")).toBeVisible();
  });

  test("a link to a team that did not play the linked season says what was dropped", async ({ page }) => {
    await page.goto(`${SEASON}?case=missingTeam&t=1&y=2025-26&in=2012-13&r=2`);
    await expect(
      page.getByText("Bayport Lanterns did not play in 2012-13, so Northfield Kestrels is the team it replaces."),
    ).toBeVisible();
    await expect(page.getByRole("combobox", { name: "Plays in the season" })).toHaveValue("2012-13");
  });

  test("a link with a real season and team opens them without a note", async ({ page }) => {
    await page.goto(`${SEASON}?t=1&y=2025-26&in=2012-13&r=2&seed=7`);
    await expect(page.getByRole("combobox", { name: "Plays in the season" })).toHaveValue("2012-13");
    await expect(page.getByRole("button", { name: /Takes the place of/ })).toHaveText("Bayport Lanterns");
    await playButton(page).click();
    await expect(page.getByText("Seed 7: the same choices give the same seasons.")).toBeVisible();
  });

  test("New games moves the focus to the new result", async ({ page }) => {
    await playFirst(page);
    await page.getByRole("button", { name: "New games" }).click();
    await expect(page.getByText("Seed 43: the same choices give the same seasons.")).toBeVisible();
    await expect(resultHeading(page)).toBeFocused();
  });

  test("Takes the place of opens the teams of that season from the keyboard", async ({ page }) => {
    await page.goto(SEASON);
    const takes = page.getByRole("button", { name: /Takes the place of/ });
    await takes.focus();
    await page.keyboard.press("Enter");
    const dialog = page.getByRole("dialog", { name: /Choose the team it replaces in 2025-26/ });
    await expect(dialog).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(takes).toBeFocused();
  });

  test("the share button is on the page", async ({ page }) => {
    await page.goto(SEASON);
    await expect(page.getByRole("button", { name: "Copy link" })).toBeVisible();
  });

  for (const width of WIDTHS) {
    test(`keeps the page free of sideways scroll at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await playFirst(page);
      await expectNoSidewaysScroll(page);
      await page.getByRole("button", { name: "Change team" }).focus();
      await expectNoSidewaysScroll(page);
    });
  }

  for (const scheme of ["light", "dark"] as const) {
    test(`has no accessibility violations in ${scheme}`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await playFirst(page);
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations).toEqual([]);
    });
  }
});

const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));

/** Serves the fixture data files for the real route, which fetches them from /data/. Missing files answer 404. */
async function serveFixtureData(page: Page): Promise<void> {
  await page.route("**/data/**", async (route) => {
    const name = new URL(route.request().url()).pathname.replace(/^.*\/data\//, "");
    const file = `${FIXTURE_DIR}${name}`;
    if (!/\.(json|bin)$/.test(name) || !existsSync(file)) {
      await route.fulfill({ status: 404, body: "" });
      return;
    }
    const type = name.endsWith(".bin") ? "application/octet-stream" : "application/json";
    await route.fulfill({ status: 200, contentType: type, body: readFileSync(file) });
  });
}

test.describe("season simulator on the site", () => {
  test("Play runs the live engine on the fixture data", async ({ page }) => {
    await serveFixtureData(page);
    await page.goto("/season/");
    await expect(page.getByRole("heading", { level: 1, name: "Season simulator" })).toBeVisible();
    await playButton(page).click();
    await expect(page.getByText(/^Usually between \d+ and \d+ wins if the season is played again\.$/)).toBeVisible({
      timeout: 60_000,
    });
    await expectNoSidewaysScroll(page);
  });
});
