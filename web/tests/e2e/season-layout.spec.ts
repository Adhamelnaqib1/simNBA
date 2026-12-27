import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import AxeBuilder from "@axe-core/playwright";
import { type Page, expect, test } from "@playwright/test";

import { announcedCount, expectNoSidewaysScroll, recordSpoken } from "./helpers";

// The season simulator's test page shows sample numbers: 2025-26 and 2012-13, four fixture teams each.
const SEASON = "/parts/season/";
const PLAY_NAME = "Play 2,000 seasons";
const STALE_TEXT = "You changed something. Play again to see the new result.";
const SAMPLE_BUILT_NAME = /^(Northfield|Bayport|Cold River|Halvard) in the 2025-26 season$/;
const WIDTHS = [320, 390, 1100, 1360] as const;

const playButton = (page: Page) => page.getByRole("button", { name: PLAY_NAME });
const resultHeading = (page: Page) => page.getByRole("heading", { level: 2 }).filter({ hasText: " in the 2025-26 season" });

/** Opens the page, plays the first season, and waits for its result. */
async function playFirst(page: Page, path = SEASON): Promise<void> {
  await page.goto(path);
  await playButton(page).click();
  await expect(resultHeading(page)).toBeVisible();
}

test.describe("season simulator page", () => {
  test("opens on the first visit's team and season, in words", async ({ page }) => {
    await page.goto(SEASON);
    await expect(page.getByRole("heading", { level: 1, name: "Halvard, 2025-26" })).toBeVisible();
    await expect(page.getByRole("combobox", { name: "Plays in the season" })).toHaveValue("2025-26");
    await expect(page.getByRole("button", { name: "Takes the place of" })).toBeVisible();
    await expect(page.getByText("Press Play to see the seasons.")).toBeVisible();
    await expect(playButton(page)).toBeEnabled();
  });

  test("the first Play is announced once", async ({ page }) => {
    await page.goto(SEASON);
    await recordSpoken(page);
    await playButton(page).click();
    await expect(resultHeading(page)).toBeVisible();
    await expect.poll(() => announcedCount(page, "Numbers updated"), { timeout: 20000 }).toBeGreaterThanOrEqual(1);
    expect(await announcedCount(page, "Numbers updated")).toBe(1);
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
    await expect(page.getByText(/^Test seasons 2024-25 and 2025-26: the typical miss was \d\.\d wins/)).toBeVisible();
    await expect(page.getByText(/real win totals \(\d+%\) were inside the range, which aims at 95%\./)).toBeVisible();
    await expect(page.getByText("The test's ratings stopped at 2023-24; the page's also cover 2025-26.")).toBeVisible();
    // Each thing the estimate box says is said once: the tiers, and the one rating from its first season.
    await expect(page.getByText(/One rating covers all of a player's seasons since \d{4}-\d{2}\./)).toHaveCount(1);
    await expect(page.getByText(/Built from play-by-play/)).toHaveCount(1);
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

const THIRTY = `${SEASON}?case=thirty`;
const EAST_TABLE = "section[aria-label='Eastern conference standings']";
const WEST_TABLE = "section[aria-label='Western conference standings']";

/** Opens the thirty-team case and plays it: fifteen teams a conference, 82 games. */
async function playThirty(page: Page): Promise<void> {
  await page.goto(THIRTY);
  await playButton(page).click();
  await expect(page.getByRole("heading", { level: 2 }).filter({ hasText: " in the 2025-26 season" })).toBeVisible();
}

/**
 * Presses Play from the page's script, so the page does not first scroll the button into view: the
 * result is then far enough down that the reveal has to move the page.
 */
async function pressPlayByScript(page: Page): Promise<void> {
  await playButton(page).evaluate((button: HTMLElement) => button.click());
}

/** Counts the standings cells whose text is wider than the cell: they would be cut off or spill over. */
async function overflowingCells(page: Page): Promise<string[]> {
  return page.evaluate(() =>
    [...document.querySelectorAll("section[aria-label$='conference standings'] th, section[aria-label$='conference standings'] td")]
      .filter((cell) => cell.scrollWidth > cell.clientWidth + 0.5)
      .map((cell) => cell.textContent ?? ""),
  );
}

test.describe("season page with thirty teams", () => {
  test("the standings sit under the editor, after the place in the conference", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await playThirty(page);
    const place = await page.getByRole("heading", { level: 3, name: "Place in the conference" }).boundingBox();
    const standings = await page.getByRole("heading", { level: 2, name: "Standings" }).boundingBox();
    expect(place).not.toBeNull();
    expect(standings).not.toBeNull();
    expect(standings?.y ?? 0).toBeGreaterThan(place?.y ?? 0);
  });

  test("both conferences sit side by side on a wide page and stack on a phone", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await playThirty(page);
    const eastWide = await page.locator(EAST_TABLE).boundingBox();
    const westWide = await page.locator(WEST_TABLE).boundingBox();
    expect(Math.abs((eastWide?.y ?? 0) - (westWide?.y ?? 1))).toBeLessThan(2);
    expect(westWide?.x ?? 0).toBeGreaterThan(eastWide?.x ?? 0);
    await page.setViewportSize({ width: 390, height: 844 });
    const eastPhone = await page.locator(EAST_TABLE).boundingBox();
    const westPhone = await page.locator(WEST_TABLE).boundingBox();
    expect(westPhone?.y ?? 0).toBeGreaterThanOrEqual((eastPhone?.y ?? 0) + (eastPhone?.height ?? 0) - 1);
  });

  test("each conference lists its fifteen teams, the long names whole and the built team marked in words", async ({ page }) => {
    await playThirty(page);
    await expect(page.locator(EAST_TABLE).getByRole("row")).toHaveCount(16);
    await expect(page.locator(WEST_TABLE).getByRole("row")).toHaveCount(16);
    await expect(page.getByRole("rowheader", { name: /Portland Trail Blazers/ })).toBeVisible();
    await expect(page.getByRole("rowheader", { name: /Minnesota Timberwolves/ })).toBeVisible();
    await expect(page.getByText("Your team, in place of Halvard Tides")).toBeVisible();
  });

  for (const width of WIDTHS) {
    test(`no standings text is cut off or spills out of its cell at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await playThirty(page);
      expect(await overflowingCells(page)).toEqual([]);
      await expectNoSidewaysScroll(page);
    });
  }

  test("the chart runs over the simulated win totals, with an axis named Wins and the average marked", async ({ page }) => {
    await playThirty(page);
    const figure = page.locator("figure").filter({ has: page.getByRole("switch", { name: "Show as table" }) });
    await expect(figure.getByText("Wins", { exact: true })).toBeVisible();
    await expect(figure.locator("span", { hasText: /^40$/ })).toBeVisible();
    await expect(figure.locator("line")).toHaveCount(1);
    await expect(figure.getByText(/The dashed line marks the average, \d+\.\d wins\./)).toBeVisible();
  });
});

/** Records every scrollIntoView call's behaviour before the page's scripts run. */
async function recordScrolls(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const seen: string[] = [];
    (window as unknown as { scrolls: string[] }).scrolls = seen;
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function scrollIntoView(options?: ScrollIntoViewOptions | boolean) {
      seen.push(typeof options === "object" && options?.behavior !== undefined ? options.behavior : "default");
      return original.call(this, options);
    };
  });
}

test.describe("season page motion", () => {
  test("a reader who asks for reduced motion gets the result without a smooth scroll", async ({ page }) => {
    await recordScrolls(page);
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.setViewportSize({ width: 390, height: 300 });
    await page.goto(THIRTY);
    await pressPlayByScript(page);
    await expect(page.getByRole("heading", { level: 2 }).filter({ hasText: " in the 2025-26 season" })).toBeVisible();
    const scrolls = await page.evaluate(() => (window as unknown as { scrolls: string[] }).scrolls);
    expect(scrolls.length).toBeGreaterThan(0);
    expect(scrolls.every((behavior) => behavior === "auto")).toBe(true);
  });

  test("without the request the same reveal scrolls smoothly, so the check above can fail", async ({ page }) => {
    await recordScrolls(page);
    await page.emulateMedia({ reducedMotion: "no-preference" });
    await page.setViewportSize({ width: 390, height: 300 });
    await page.goto(THIRTY);
    await pressPlayByScript(page);
    await expect(page.getByRole("heading", { level: 2 }).filter({ hasText: " in the 2025-26 season" })).toBeVisible();
    const scrolls = await page.evaluate(() => (window as unknown as { scrolls: string[] }).scrolls);
    expect(scrolls).toContain("smooth");
  });
});

test.describe("season page review checks", () => {
  test("the real record is the replaced team's, under its own city", async ({ page }) => {
    // Northfield builds and replaces Bayport in 2025-26, whose sample record is 37 and 45.
    await page.goto(`${THIRTY}&t=1&y=2025-26&in=2025-26&r=2`);
    await playButton(page).click();
    await expect(page.getByText("Bayport really won 37 and lost 45.")).toBeVisible();
  });

  test("the minutes sentence names the season played, not the season of the rosters", async ({ page }) => {
    await page.goto(`${SEASON}?t=1&y=2025-26&in=2012-13&r=2`);
    await playButton(page).click();
    await expect(page.getByText(/^Every other team plays with the minutes its players really had in the season it plays\./)).toBeVisible();
    await expect(page.getByText(/^For 2012-13 the minutes/)).toHaveCount(0);
  });

  test("a team built from an earlier year says whose roster and minutes they are", async ({ page }) => {
    await page.goto(`${SEASON}?t=1&y=2012-13&in=2025-26&r=2`);
    await expect(page.getByText("The roster and minutes are those of 2012-13; one rating per player for all his years.")).toBeVisible();
  });

  test("a team that replaces a West team says it finishes in the West", async ({ page }) => {
    // Team 3 is a West team in the sample season, so the built team's place is in the West.
    await page.goto(`${SEASON}?t=1&y=2025-26&in=2025-26&r=3`);
    await playButton(page).click();
    await expect(page.getByText("Average place in the West: 1.5, where 1 is first.")).toBeVisible();
  });

  test("changing the year writes the address", async ({ page }) => {
    await page.goto(SEASON);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(page).toHaveURL(/[?&]in=2012-13/);
  });

  test("changing the team takes the result away", async ({ page }) => {
    await playFirst(page);
    await page.getByRole("button", { name: "Change team" }).click();
    await page.getByRole("listbox", { name: /^Teams of / }).getByRole("option").nth(1).click();
    await expect(resultHeading(page)).toHaveCount(0);
  });

  test("a year whose teams are loading or failed says so on the one status line", async ({ page }) => {
    await page.goto(`${SEASON}?case=yearLate`);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(page.locator("[role=status]", { hasText: "Getting the teams of 2012-13." })).toHaveCount(1);
  });

  test("Retry by keyboard leaves the focus on the year", async ({ page }) => {
    await page.goto(`${SEASON}?case=yearFails`);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    const retry = page.getByRole("button", { name: "Retry" });
    await retry.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("combobox", { name: "Plays in the season" })).toBeFocused();
  });

  test("New games moves a seed at the largest value to 0, and the address keeps it valid", async ({ page }) => {
    await page.goto(`${SEASON}?t=1&y=2025-26&in=2025-26&r=2&seed=2147483647`);
    await playButton(page).click();
    await page.getByRole("button", { name: "New games" }).click();
    await expect(page.getByText("Seed 0: the same choices give the same seasons.")).toBeVisible();
    await expect(page).toHaveURL(/seed=0(&|$)/);
  });

  test("the wins table scrolls by keyboard, and has no accessibility violations open, light and dark, at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await playFirst(page);
      await page.locator("figure").filter({ has: page.getByRole("switch", { name: "Show as table" }) }).getByText("Show as table").click();
      const region = page.getByRole("region", { name: /^Simulated seasons by wins/ });
      await expect(region).toHaveAttribute("tabindex", "0");
      await region.focus();
      await expect(region).toBeFocused();
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations).toEqual([]);
    }
  });

  for (const width of [320, 390] as const) {
    test(`no team name or season breaks inside a word at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await playThirty(page);
      const broken = await page.evaluate(() => {
        const words = ["Timberwolves", "2025-26"];
        const found: string[] = [];
        const cells = document.querySelectorAll("section[aria-label$='conference standings'] th, section[aria-label$='conference standings'] td");
        for (const cell of cells) {
          for (const word of words) {
            const walker = document.createTreeWalker(cell, NodeFilter.SHOW_TEXT);
            let node = walker.nextNode();
            while (node !== null) {
              const text = node.textContent ?? "";
              const at = text.indexOf(word);
              if (at >= 0) {
                const range = document.createRange();
                range.setStart(node, at);
                range.setEnd(node, at + word.length);
                // A word split across lines has a box on each line; the collapsed space at a line end is no box.
                const lines = new Set([...range.getClientRects()].filter((box) => box.width > 1).map((box) => Math.round(box.top)));
                if (lines.size > 1) found.push(word);
              }
              node = walker.nextNode();
            }
          }
        }
        return found;
      });
      expect(broken).toEqual([]);
    });
  }
});

/** Changes the built team's first player's minutes by one step, as a reader does with the slider. */
async function changeMinutes(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  await page.getByRole("list", { name: "Players on the team" }).getByRole("slider").first().focus();
  await page.keyboard.press("ArrowRight");
}

test.describe("season page edits, chart and unrated players", () => {
  test("an edited team that has a result is marked stale, and Play again is there", async ({ page }) => {
    await playFirst(page);
    await changeMinutes(page);
    await expect(page.getByText(STALE_TEXT)).toBeVisible();
    await expect(page.getByRole("button", { name: "Play again" })).toBeEnabled();
  });

  test("an edited team of a past year says where it started, and Undo says its real roster again", async ({ page }) => {
    const real = page.getByText("The roster and minutes are those of 2012-13; one rating per player for all his years.", { exact: true });
    const started = page.getByText("Started from the 2012-13 roster; one rating per player for all his years.", { exact: true });
    await page.goto(`${SEASON}?t=1&y=2012-13&in=2025-26&r=2`);
    await expect(real).toBeVisible();
    await changeMinutes(page);
    await expect(started).toBeVisible();
    await expect(real).toHaveCount(0);
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(real).toBeVisible();
    await expect(started).toHaveCount(0);
  });

  test("a team of the season so far says its minutes are partial only until it is edited", async ({ page }) => {
    // The sample's season in progress is 2025-26, and the team plays in 2012-13.
    const soFar = page.getByText("Your team's minutes are only those so far");
    await page.goto(`${SEASON}?t=1&y=2025-26&in=2012-13&r=2`);
    await playButton(page).click();
    await expect(soFar).toBeVisible();
    await changeMinutes(page);
    await expect(soFar).toHaveCount(0);
    await expect(page.getByText("Your team plays with the minutes shown above.")).toBeVisible();
  });

  test("the average line sits at the average wins between the bars", async ({ page }) => {
    // The sample's first bar is 0 wins, so the average of 2.5 wins sits 3 slots from the left edge.
    await playFirst(page);
    const figure = page.locator("figure").filter({ has: page.getByRole("switch", { name: "Show as table" }) });
    const drawn = await figure.evaluate((el) => {
      const centres = [...el.querySelectorAll("svg rect")].map((rect) => Number(rect.getAttribute("x")) + Number(rect.getAttribute("width")) / 2);
      const line = el.querySelector("svg line");
      const average = /average, ([\d.]+) wins/.exec(el.textContent ?? "");
      return { centres, lineX: Number(line?.getAttribute("x1")), average: Number(average?.[1]) };
    });
    const slot = (drawn.centres[1] ?? 0) - (drawn.centres[0] ?? 0);
    expect(drawn.average).toBe(2.5);
    expect(Math.abs(drawn.lineX - (drawn.average + 0.5) * slot)).toBeLessThan(1);
  });

  test("the built team's unrated player is named, and the other teams' unrated players are counted", async ({ page }) => {
    await playFirst(page, `${SEASON}?case=unrated`);
    await expect(page.getByText("No rating, so counted as 0, which is below the average player on the floor: Tobin Greaves.")).toBeVisible();
    // Halvard is replaced, so the other three teams' unrated players count: Solheim, Lindahl and Marr.
    await expect(page.getByText("3 players on the other teams in 2025-26 have no rating and are counted as 0, which is below the average player on the floor.")).toBeVisible();
  });

  test("New games is off while a year's teams have failed to load", async ({ page }) => {
    await playFirst(page, `${SEASON}?case=yearFails`);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(page.getByText("The teams of 2012-13 could not be read. Try again.")).toBeVisible();
    await expect(page.getByRole("button", { name: "New games" })).toBeDisabled();
  });

  test("Play again is off while a year's teams have failed to load", async ({ page }) => {
    await playFirst(page, `${SEASON}?case=yearFails`);
    await changeMinutes(page);
    await page.getByRole("combobox", { name: "Plays in the season" }).selectOption("2012-13");
    await expect(page.getByText("The teams of 2012-13 could not be read. Try again.")).toBeVisible();
    await expect(page.getByRole("button", { name: "Play again" })).toBeDisabled();
  });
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
    await expect(page.getByRole("heading", { level: 1, name: /, 2025-26$/ })).toBeVisible();
    await playButton(page).click();
    await expect(page.getByText(/^Usually between \d+ and \d+ wins if the season is played again\.$/)).toBeVisible({
      timeout: 60_000,
    });
    await expectNoSidewaysScroll(page);
  });

  test("the live page has no accessibility violations after Play", async ({ page }) => {
    await serveFixtureData(page);
    await page.goto("/season/");
    await playButton(page).click();
    await expect(page.getByText(/^Usually between \d+ and \d+ wins if the season is played again\.$/)).toBeVisible({
      timeout: 60_000,
    });
    const results = await new AxeBuilder({ page }).analyze();
    expect(results.violations).toEqual([]);
  });
});
