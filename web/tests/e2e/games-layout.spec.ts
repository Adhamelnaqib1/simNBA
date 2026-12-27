import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import AxeBuilder from "@axe-core/playwright";
import { type Locator, type Page, expect, test } from "@playwright/test";

import { announcedCount, expectNoSidewaysScroll, recordSpoken } from "./helpers";

// The simulator test page shows sample numbers (the Halvard and Northfield fixture teams).
const SIMULATOR = "/parts/simulator/";
const PLAY_NAME = "Play 2,000 games";

/** One side of the page: its heading, title and buttons, and its team editor (named "Home team" or "Away team"). */
const sideRegion = (page: Page, side: "Home" | "Away") => page.getByRole("group", { name: side, exact: true });
/** The value of one address parameter of the page right now. */
const urlParam = (page: Page, name: string): string | null => new URL(page.url()).searchParams.get(name);

test.describe("simulator page", () => {
  test("opens on the first-visit teams, each side with its title and year, and waits for Play", async ({ page }) => {
    await page.goto(SIMULATOR);
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
    await expect(sideRegion(page, "Home").getByText("Halvard, 2025-26", { exact: true })).toBeVisible();
    await expect(sideRegion(page, "Away").getByText("Northfield, 2025-26", { exact: true })).toBeVisible();
    await expect(page.getByText("Press Play to see the games.")).toBeVisible();
    await expect(playButton(page)).toBeEnabled();
  });

  test("Play shows who wins, with the range in words", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(page.getByRole("heading", { level: 2, name: "Halvard win chance" })).toBeVisible();
    await expect(page.getByText(/if you play them all again\./)).toBeVisible();
    await expect(page.getByText("Seed 42: the same link gives the same games.")).toBeVisible();
  });

  test("keeps the page free of sideways scroll", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(page.getByRole("heading", { level: 2, name: "Halvard win chance" })).toBeVisible();
    await expectNoSidewaysScroll(page);
  });

  for (const scheme of ["light", "dark"] as const) {
    test(`has no accessibility violations in ${scheme}`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(SIMULATOR);
      await playButton(page).click();
      await expect(page.getByRole("heading", { level: 2, name: "Halvard win chance" })).toBeVisible();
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
    // The simulator and trade lab also read draws.bin, so the binary files are served too.
    if (!/\.(json|bin)$/.test(name) || !existsSync(file)) {
      await route.fulfill({ status: 404, body: "" });
      return;
    }
    const type = name.endsWith(".bin") ? "application/octet-stream" : "application/json";
    await route.fulfill({ status: 200, contentType: type, body: readFileSync(file) });
  });
}

/** Moves the page's fake clock on in 50 ms steps, so React draws each change before the next timer fires. */
async function advanceClock(page: Page, ms: number): Promise<void> {
  for (let left = ms; left > 0; left -= 50) await page.clock.runFor(Math.min(50, left));
}

/** Advances the fake clock until the check passes, failing after 20 s of fake time. */
async function advanceUntil(page: Page, check: () => Promise<boolean>): Promise<void> {
  for (let step = 0; step < 400; step += 1) {
    if (await check()) return;
    await advanceClock(page, 50);
  }
  throw new Error("the check never passed");
}

// The top Play button comes first; the idle panel under the sides has one of its own with the same name.
const playButton = (page: Page) => page.getByRole("button", { name: PLAY_NAME }).first();
const resultHeading = (page: Page, text: string) => page.getByRole("heading", { level: 2, name: text });

/** No mark on a before-after figure shares any area with its numbers. Each figure's grid runs name, mark, numbers in threes. */
async function expectNoMarkOverlap(page: Page): Promise<void> {
  const overlaps = await page.evaluate(() => {
    const found: string[] = [];
    document.querySelectorAll("figure").forEach((figure) => {
      const spans = Array.from(figure.querySelectorAll(":scope > span"));
      for (let i = 0; i + 2 < spans.length; i += 3) {
        const mark = spans[i + 1]?.getBoundingClientRect();
        const ends = spans[i + 2]?.getBoundingClientRect();
        if (mark === undefined || ends === undefined || ends.width === 0) continue;
        const across = mark.left < ends.right - 0.5 && ends.left < mark.right - 0.5;
        const down = mark.top < ends.bottom - 0.5 && ends.top < mark.bottom - 0.5;
        if (across && down) found.push(`${spans[i + 1]?.textContent ?? ""} runs over its numbers`);
      }
    });
    return found;
      });
  expect(overlaps).toEqual([]);
}

/** Scrolls the element into view and gives its box once it no longer moves: a press while a list still scrolls is lost. */
async function stillBox(target: Locator): Promise<{ x: number; y: number; width: number; height: number }> {
  await target.scrollIntoViewIfNeeded();
  let last = "";
  await expect
    .poll(async () => {
      const before = last;
      last = JSON.stringify(await target.boundingBox());
      return last !== "null" && last === before;
    })
    .toBe(true);
  const box = await target.boundingBox();
  if (box === null) throw new Error("the element has no box");
  return box;
}

/** The value of every slider in the section, read once the sliders are drawn. */
async function sliderValues(section: Locator): Promise<string[]> {
  const sliders = section.getByRole("slider");
  await expect(sliders.first()).toBeVisible();
  return sliders.evaluateAll((els) => els.map((el) => (el as HTMLInputElement).value));
}

/** Presses Tab until the control has focus: how a keyboard reader gets there. Fails if it never does. */
async function tabTo(page: Page, control: Locator): Promise<void> {
  for (let presses = 0; presses < 150; presses += 1) {
    if (await control.evaluate((el) => el === document.activeElement)) return;
    await page.keyboard.press("Tab");
  }
  throw new Error("Tab never reached the control");
}

test.describe("simulator page, two team editors", () => {
  test("Change team on the away side lists the earlier years, and that side takes the year it picks", async ({ page }) => {
    await page.goto(SIMULATOR);
    await sideRegion(page, "Away").getByRole("button", { name: "Change team" }).click();
    const dialog = page.getByRole("dialog", { name: "Choose a team, away" });
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Tides/ }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard 2025-26 against Halvard 2012-13" })).toBeVisible();
    await expect(sideRegion(page, "Away").getByText("Halvard, 2012-13", { exact: true })).toBeVisible();
    // The address is written a moment after the page changes, so it is read with a poll.
    await expect.poll(() => urlParam(page, "ay")).toBe("2012-13");
    expect(urlParam(page, "hy")).toBe("2025-26");
  });

  test("picking the team and year already on the board changes nothing, so no undo is added", async ({ page }) => {
    await page.goto(SIMULATOR);
    const home = sideRegion(page, "Home");
    await home.getByRole("button", { name: "Change team" }).click();
    const dialog = page.getByRole("dialog", { name: "Choose a team, home" });
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Tides/ }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard 2012-13 against Northfield 2025-26" })).toBeVisible();
    // The same team in the same year again: it is already on the board, so this must not be a step of its own.
    await home.getByRole("button", { name: "Change team" }).click();
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Tides/ }).click();
    await home.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
  });

  test("the first Play is announced once, and focus stays on the Play button", async ({ page }) => {
    await page.goto(SIMULATOR);
    await recordSpoken(page);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect.poll(() => announcedCount(page, "Numbers updated"), { timeout: 20000 }).toBeGreaterThanOrEqual(1);
    expect(await announcedCount(page, "Numbers updated")).toBe(1);
    await expect(playButton(page)).toBeFocused();
  });

  test("a link with only one team opens both sides and waits for Play", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=${HALVARD_ID}&hy=2025-26`);
    await expect(sideRegion(page, "Home").getByText("Halvard, 2025-26", { exact: true })).toBeVisible();
    // The side the link does not name opens on its default, not on the other side's team.
    await expect(sideRegion(page, "Away").getByText("Northfield, 2025-26", { exact: true })).toBeVisible();
    await expect(page.getByText("Press Play to see the games.")).toBeVisible();
    await expect(resultHeading(page, "Halvard win chance")).toHaveCount(0);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
  });

  test("after a swap, the Home side is still the left one, and the Away side keeps its own colour", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(SIMULATOR);
    const home = sideRegion(page, "Home");
    const away = sideRegion(page, "Away");
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(home).toContainText("Northfield");
    const homeBox = await home.boundingBox();
    const awayBox = await away.boundingBox();
    if (homeBox === null || awayBox === null) throw new Error("the sides have no box");
    expect(homeBox.x).toBeLessThan(awayBox.x);
    const edgeOf = (side: Locator) => side.evaluate((el) => getComputedStyle(el).borderTopColor);
    const homeEdge = await edgeOf(home);
    const awayEdge = await edgeOf(away);
    expect(awayEdge).not.toBe("");
    expect(awayEdge).not.toBe(homeEdge);
  });

  test("the two Add player buttons have their own ids, and no id repeats on the page", async ({ page }) => {
    await page.goto(SIMULATOR);
    const addButtons = page.getByRole("button", { name: "Add player" });
    await expect(addButtons).toHaveCount(2);
    const ids = await addButtons.evaluateAll((els) => els.map((el) => el.id));
    expect(ids[0]).not.toBe("");
    expect(ids[0]).not.toBe(ids[1]);
    const all = await page.locator("[id]").evaluateAll((els) => els.map((el) => el.id));
    expect(new Set(all).size).toBe(all.length);
  });

  test("a link that leaves the away team out of its year says so on the away side", async ({ page }) => {
    await page.goto(`/parts/simulator/?case=noHalvard2012&h=${NORTHFIELD_ID}&hy=2025-26&a=4&ay=2012-13`);
    await expect(
      page.getByText(/^Halvard Tides did not play in 2012-13, so .+ is shown instead\.$/),
    ).toBeVisible();
  });

  test("New games moves the seed in the address, and wraps from the largest seed to 0", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await page.getByRole("button", { name: "New games" }).click();
    await expect.poll(() => urlParam(page, "seed")).toBe("43");
    await page.goto(`${SIMULATOR}?h=${HALVARD_ID}&a=${NORTHFIELD_ID}&seed=2147483647`);
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await page.getByRole("button", { name: "New games" }).click();
    await expect.poll(() => urlParam(page, "seed")).toBe("0");
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
  });

  test("the very same team on both sides is told apart by (home) and (away), in the labels", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=4&hy=2025-26&a=4&ay=2025-26`);
    await expect(page.getByRole("heading", { level: 1, name: "Halvard 2025-26 (home) against Halvard 2025-26 (away)" })).toBeVisible();
    // The note under the title does not repeat the word: it names the team, not the label.
    await expect(page.getByText("Halvard 2025-26 plays at home.", { exact: true })).toBeVisible();
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard 2025-26 (home) win chance")).toBeVisible();
    await expect(page.getByText("Halvard 2025-26 (away) wins", { exact: false })).toBeVisible();
  });

  test("the same player may stand on both sides, and Play works", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=4&hy=2025-26&a=4&ay=2012-13`);
    await expect(sideRegion(page, "Home").getByText(QUINCY).first()).toBeVisible();
    await expect(sideRegion(page, "Away").getByText(QUINCY).first()).toBeVisible();
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard 2025-26 win chance")).toBeVisible();
  });

  test("swap keeps each editor's own undo: the change made on one side stays with it", async ({ page }) => {
    await page.goto(SIMULATOR);
    await sideRegion(page, "Home").getByRole("button", { name: "Change team" }).click();
    await page.getByRole("dialog", { name: "Choose a team, home" }).getByRole("option", { name: /Foxes/ }).click();
    await expect(sideRegion(page, "Home").getByText("Cold River, 2025-26", { exact: true })).toBeVisible();
    await expect(sideRegion(page, "Home").getByRole("button", { name: "Undo" })).not.toHaveAttribute("aria-disabled", "true");
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Northfield against Cold River" })).toBeVisible();
    // The change went with its editor: Undo is on for the side that now stands away, and off for the other.
    await expect(sideRegion(page, "Away").getByRole("button", { name: "Undo" })).not.toHaveAttribute("aria-disabled", "true");
    await expect(sideRegion(page, "Home").getByRole("button", { name: "Undo" })).toHaveAttribute("aria-disabled", "true");
    await sideRegion(page, "Away").getByRole("button", { name: "Undo" }).click();
    await expect(sideRegion(page, "Away").getByText("Halvard, 2025-26", { exact: true })).toBeVisible();
  });

  test("the address holds both years after a pick, an edit and a swap", async ({ page }) => {
    await page.goto(SIMULATOR);
    await sideRegion(page, "Away").getByRole("button", { name: "Change team" }).click();
    const dialog = page.getByRole("dialog", { name: "Choose a team, away" });
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Tides/ }).click();
    await expect.poll(() => urlParam(page, "ay")).toBe("2012-13");
    expect(urlParam(page, "hy")).toBe("2025-26");
    await sideRegion(page, "Home").getByRole("button", { name: "Change team" }).click();
    await page.getByRole("dialog", { name: "Choose a team, home" }).getByRole("option", { name: /Kestrels/ }).click();
    await expect.poll(() => urlParam(page, "h")).toBe("1");
    expect(urlParam(page, "hy")).toBe("2025-26");
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect.poll(() => urlParam(page, "hy")).toBe("2012-13");
    expect(urlParam(page, "ay")).toBe("2025-26");
    expect(urlParam(page, "h")).toBe("4");
    expect(urlParam(page, "a")).toBe("1");
  });

  test("a link without years opens both sides in 2025-26 and writes their years", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=4&a=1`);
    await expect.poll(() => urlParam(page, "hy")).toBe("2025-26");
    expect(urlParam(page, "ay")).toBe("2025-26");
    await expect(sideRegion(page, "Home").getByText("Halvard, 2025-26", { exact: true })).toBeVisible();
  });

  test("a link with a team missing in its year opens that side on its default, and says so", async ({ page }) => {
    await page.goto(`/parts/simulator/?case=noHalvard2012&h=4&hy=2012-13&a=1&ay=2025-26`);
    await expect(page.getByText("Halvard Tides did not play in 2012-13, so Halvard Tides in 2025-26 is shown instead.")).toBeVisible();
    await expect(sideRegion(page, "Home").getByText("Halvard, 2025-26", { exact: true })).toBeVisible();
    await expect(sideRegion(page, "Away").getByText("Northfield, 2025-26", { exact: true })).toBeVisible();
  });

  test("a broken link opens with what is valid and names what was left out", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=999999&a=${NORTHFIELD_ID}`);
    const note = page.getByRole("region", { name: "Left out of the shared link" });
    await expect(note.getByText("The home team is not in the data, so it was left out.")).toBeVisible();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
  });

  test("opening a dialog does not mark the result stale; editing does", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await sideRegion(page, "Home").getByRole("button", { name: "Change team" }).click();
    await expect(page.getByRole("dialog", { name: "Choose a team, home" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByText("You changed something. Play again to see the new result.")).toHaveCount(0);
    await sideRegion(page, "Home").getByRole("button", { name: "Change team" }).click();
    await page.getByRole("dialog", { name: "Choose a team, home" }).getByRole("option", { name: /Kestrels/ }).click();
    await expect(page.getByText("You changed something. Play again to see the new result.")).toBeVisible();
  });

  test("a change after a run dims the result until Play is pressed again", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(page.getByText("You changed something. Play again to see the new result.")).toBeVisible();
    await playButton(page).click();
    await expect(resultHeading(page, "Northfield win chance")).toBeVisible();
    await expect(page.getByText("You changed something. Play again to see the new result.")).toHaveCount(0);
  });

  test("after a swap the old result keeps its own team names, dimmed, and offers Play again", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(resultHeading(page, "Northfield win chance")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Play again" })).toBeVisible();
    // The dimming fades in over the short transition, so the opacity is read until it settles.
    await expect
      .poll(() => resultHeading(page, "Halvard win chance").evaluate((el) => Number(getComputedStyle(el.parentElement as HTMLElement).opacity)))
      .toBeLessThan(1);
  });

  test("after Change team on the home side the old result still names the team that played", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await sideRegion(page, "Home").getByRole("button", { name: "Change team" }).click();
    await page.getByRole("dialog", { name: "Choose a team, home" }).getByRole("option", { name: /Foxes/ }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Cold River against Northfield" })).toBeVisible();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(resultHeading(page, "Cold River win chance")).toHaveCount(0);
  });

  test("the away share is what the home share leaves, so the two add up to 100%", async ({ page }) => {
    // The tie case wins 50.5% for the home side: the away side must take its share from the same rule.
    await page.goto("/parts/simulator/?case=tie");
    await playButton(page).click();
    await expect(page.getByText("51%", { exact: true })).toBeVisible();
    await expect(page.getByText("Northfield wins 49%.")).toBeVisible();
  });

  test("the second answer is announced once, not twice", async ({ page }) => {
    await page.goto(SIMULATOR);
    await recordSpoken(page);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await page.getByRole("button", { name: "Play again" }).click();
    // One announcement for each of the two answers: the second is not said twice.
    await expect.poll(() => announcedCount(page, "Numbers updated"), { timeout: 20000 }).toBeGreaterThanOrEqual(2);
    expect(await announcedCount(page, "Numbers updated")).toBe(2);
  });

  test("Play again moves focus to the new result, because the button it was on is gone", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await page.getByRole("button", { name: "Play again" }).click();
    await expect(page.getByRole("heading", { level: 2, name: /win chance$/ })).toBeFocused();
  });

  test("the idle panel under the sides has its own Play, and Play from there shows the result", async ({ page }) => {
    await page.goto(SIMULATOR);
    const panel = page.getByRole("region", { name: "Simulated games" });
    await expect(panel.getByText("Press Play to see the games.")).toBeVisible();
    await panel.getByRole("button", { name: PLAY_NAME }).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(resultHeading(page, "Halvard win chance")).toBeInViewport();
  });

  test("the idle panel's Play, pressed with the keyboard, moves focus to the new result, not the page", async ({ page }) => {
    await page.goto(SIMULATOR);
    const panel = page.getByRole("region", { name: "Simulated games" });
    await panel.getByRole("button", { name: PLAY_NAME }).focus();
    await page.keyboard.press("Enter");
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(page.getByRole("heading", { level: 2, name: /win chance$/ })).toBeFocused();
  });

  test("the two sides are named apart: Home and Away, their team editors, and their players", async ({ page }) => {
    await page.goto(SIMULATOR);
    await expect(page.getByRole("group", { name: "Home", exact: true })).toContainText("Halvard, 2025-26");
    await expect(page.getByRole("group", { name: "Away", exact: true })).toContainText("Northfield, 2025-26");
    await expect(page.getByRole("region", { name: "Home team", exact: true })).toBeVisible();
    await expect(page.getByRole("region", { name: "Away team", exact: true })).toBeVisible();
    await expect(page.getByRole("region", { name: "Players, home team", exact: true })).toBeVisible();
    await expect(page.getByRole("region", { name: "Players, away team", exact: true })).toBeVisible();
    // The visible heading stays "Players" on each side.
    await expect(page.getByRole("region", { name: "Players, away team", exact: true }).getByRole("heading", { name: "Players", exact: true })).toBeVisible();
    await expect(page.getByRole("region", { name: "Players, away team", exact: true }).getByRole("button", { name: "Change minutes" })).toBeVisible();
  });

  test("a shared link with both teams plays at once", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=${HALVARD_ID}&a=${NORTHFIELD_ID}`);
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
  });

  test("names the players with no rating, in one line", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(page.getByText("No rating, counted as 0: Tobin Greaves and Marek Solheim.")).toBeVisible();
  });

  test("says players of different years are compared by one rating per player, in today's league", async ({ page }) => {
    await page.goto(SIMULATOR);
    await expect(
      page.getByText("Players of different years are compared by one rating per player, for all his years, in today's league."),
    ).toBeVisible();
  });

  test("the keyboard alone gets from the top of the page to the result", async ({ page }) => {
    await page.goto(SIMULATOR);
    await expect(playButton(page)).toBeVisible();
    for (let i = 0; i < 60; i += 1) {
      await page.keyboard.press("Tab");
      const onPlay = await page.evaluate(() => document.activeElement?.textContent === "Play 2,000 games");
      if (onPlay) break;
    }
    await page.keyboard.press("Enter");
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
  });
});

test.describe("simulator page on a phone", () => {
  test.skip(({ viewport }) => (viewport?.width ?? 0) > 500, "phone only");

  test("Play brings the result into view", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeInViewport();
  });

  test("the sides stack, home first, and a shared link that plays by itself does not scroll the page", async ({ page }) => {
    await page.goto(`${SIMULATOR}?h=${HALVARD_ID}&a=${NORTHFIELD_ID}`);
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    const home = await sideRegion(page, "Home").boundingBox();
    const away = await sideRegion(page, "Away").boundingBox();
    expect(away?.y ?? 0).toBeGreaterThanOrEqual((home?.y ?? 0) + (home?.height ?? 0));
  });
});

test.describe("simulator page layout", () => {
  test("the sides stand side by side at 1360px, home on the left, and each is at least 450px wide", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(SIMULATOR);
    const home = await sideRegion(page, "Home").boundingBox();
    const away = await sideRegion(page, "Away").boundingBox();
    expect(home?.width ?? 0).toBeGreaterThanOrEqual(450);
    expect(away?.width ?? 0).toBeGreaterThanOrEqual(450);
    expect(home?.x ?? 0).toBeLessThan(away?.x ?? 0);
    expect(Math.abs((home?.y ?? 0) - (away?.y ?? 0))).toBeLessThan(2);
  });

  test("the test note keeps a section gap below the result panel", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    const note = await page.getByText("This is an estimate.").elementHandle();
    // Both places are read in one step: on a phone the page is still scrolling to the result.
    const gap = await page
      .getByRole("region", { name: "Simulated games" })
      .evaluate((panel, below) => (below as Element).getBoundingClientRect().top - panel.getBoundingClientRect().bottom, note);
    expect(gap).toBeGreaterThanOrEqual(20);
  });
});

test.describe("simulator page on the site", () => {
  test("plays the game from the served files and shows the win numbers", async ({ page }) => {
    await serveFixtureData(page);
    await page.goto("/simulator/");
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
    await playButton(page).click();
    await expect(page.getByRole("heading", { level: 2, name: /win chance/ })).toBeVisible();
    await expect(page.getByText(/not connected/i)).toHaveCount(0);
  });
});

const TRADE = "/parts/trade/";
const AWAY_PLAYER = "Put Pia Lindqvist on the bench of Northfield";

test.describe("trade lab", () => {
  test("a bare address opens with the first-visit teams and says what to do at the top of the lab", async ({ page }) => {
    await page.goto(TRADE);
    await expect(page.getByText("Tap or drag a player into the middle.")).toBeVisible();
    await expect(page.getByText("Choose two teams, then tap a player.")).toHaveCount(0);
    await expect(page.getByText("Choose both teams first.")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

  test("opens with nobody chosen and says the first thing to do", async ({ page }) => {
    // A broken team opens the lab as it did before the first-visit teams: nobody chosen.
    await page.goto(`${TRADE}?a=999999`);
    await expect(page.getByRole("heading", { level: 1, name: "Trade lab" })).toBeVisible();
    await expect(page.getByText("Choose two teams, then tap a player.").first()).toBeVisible();
    await expect(page.getByText("Salaries and trade rules are not checked.")).toBeVisible();
    await expect(page.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

  test("choosing two teams names the trade and invites a tap into the middle", async ({ page }) => {
    await page.goto(`${TRADE}?a=999999`);
    await page.getByRole("region", { name: "First team players" }).getByRole("button", { name: /^(Choose|Change) team$/ }).click();
    await page.getByRole("dialog", { name: "Choose the first team" }).getByText("Halvard Tides").click();
    await page.getByRole("region", { name: "Second team players" }).getByRole("button", { name: /^(Choose|Change) team$/ }).click();
    await page.getByRole("dialog", { name: "Choose the second team" }).getByText("Northfield Kestrels").click();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard and Northfield trade" })).toBeVisible();
    await expect(page.getByText("Tap or drag a player into the middle.").first()).toBeVisible();
  });

  test("sending a player puts the player in the lane and shows both teams after the trade", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toBeVisible();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard after the trade" })).toBeVisible();
    await expect(page.getByRole("region", { name: "Northfield after the trade" })).toBeVisible();
  });

  test("a player may not go to the other team's bench", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: /^Pia Lindqvist, position/ }).click();
    await page.getByRole("button", { name: new RegExp(`^${AWAY_PLAYER}`) }).first().click();
    // The board's refusal is said in its live status line, which is visually hidden.
    await expect(page.getByRole("status").filter({ hasText: "Send players to the lane tray of the other team." })).toHaveCount(1);
  });

  test("undo steps back through the trade", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toBeVisible();
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toHaveCount(0);
  });

  test("the change in net rating is a big figure with its sentence beside it, and space before the bars", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    const panel = page.getByRole("region", { name: "Halvard after the trade" });
    await expect(panel.getByText("Change in net rating")).toBeVisible();
    await expect(panel.getByText(/^(Better|Worse) by |^No change/)).toHaveCount(1);
    const figure = await panel.locator("[data-size='side']").boundingBox();
    const firstBar = await panel.getByText("Net rating", { exact: true }).boundingBox();
    expect(figure).not.toBeNull();
    expect(firstBar).not.toBeNull();
    if (figure === null || firstBar === null) return;
    expect(firstBar.y - (figure.y + figure.height)).toBeGreaterThanOrEqual(16);
  });

  // One trade that makes Halvard worse and one that makes it better; the second one's range before
  // the trade is below zero at both ends.
  for (const [sent, word] of [
    [133, "Worse"],
    [141, "Better"],
  ] as const) {
    test(`the words say ${word.toLowerCase()} in step with the before and after numbers of the net row`, async ({ page }) => {
      await page.goto(`${TRADE}?a=4&b=1&ao=${sent}`);
      const panel = page.getByRole("region", { name: "Halvard after the trade", exact: true });
      const netRow = panel.locator("figure").filter({ hasText: "Net rating" });
      // The row's two ends read "A to B": the first is before, the second after. Each one's middle is compared.
      const ends = netRow.getByText(/ to /);
      await expect(ends).toHaveCount(2);
      const [before = NaN, after = NaN] = (await ends.allTextContents()).map((text) => {
        const match = /(\S+) to (\S+)/.exec(text.replaceAll("\u2212", "-"));
        return (Number(match?.[1]) + Number(match?.[2])) / 2;
      });
      expect(Number.isFinite(before), `before: ${before}`).toBe(true);
      expect(Number.isFinite(after), `after: ${after}`).toBe(true);
      expect(word === "Better" ? after > before : after < before, `from ${before} to ${after}`).toBe(true);
      await expect(panel.getByText(/^(Better|Worse) by |^No change/)).toHaveText(new RegExp(`^${word} by `));
    });
  }

  test("on a wide screen the first team, the lane and the second team sit left to right, the courts the same width", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    const first = await page.getByRole("region", { name: "Halvard players" }).boundingBox();
    const lane = await page.getByRole("list", { name: "To Northfield" }).boundingBox();
    const second = await page.getByRole("region", { name: "Northfield players" }).boundingBox();
    expect(first).not.toBeNull();
    expect(lane).not.toBeNull();
    expect(second).not.toBeNull();
    if (first === null || lane === null || second === null) return;
    expect(first.x + first.width).toBeLessThanOrEqual(lane.x);
    expect(lane.x + lane.width).toBeLessThanOrEqual(second.x);
    expect(Math.abs(first.width - second.width)).toBeLessThan(1);
    expect(lane.width).toBeLessThan(first.width);
  });

  test("on a phone the first team, the lane and the second team stack in that order", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    const first = await page.getByRole("region", { name: "Halvard players" }).boundingBox();
    const lane = await page.getByRole("list", { name: "To Northfield" }).boundingBox();
    const second = await page.getByRole("region", { name: "Northfield players" }).boundingBox();
    if (first === null || lane === null || second === null) {
      throw new Error("a team or the lane is not drawn");
    }
    expect(first.y + first.height).toBeLessThanOrEqual(lane.y);
    expect(lane.y + lane.height).toBeLessThanOrEqual(second.y);
  });

  test("the two teams' send buttons line up, and the results keep a section gap from the buttons and the note", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await expect(page.getByText("This is an estimate.")).toBeVisible();
    const sendFirst = await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).boundingBox();
    const sendSecond = await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Send a player" }).boundingBox();
    const minutesFirst = await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Change minutes" }).boundingBox();
    const panel = await page.getByRole("region", { name: "Halvard after the trade" }).boundingBox();
    const note = await page.getByText("This is an estimate.").boundingBox();
    if (sendFirst === null || sendSecond === null || minutesFirst === null || panel === null || note === null) {
      throw new Error("a button, the results panel or the note is not drawn");
    }
    expect(Math.abs(sendFirst.y - sendSecond.y)).toBeLessThan(1);
    expect(panel.y - (minutesFirst.y + minutesFirst.height)).toBeGreaterThanOrEqual(20);
    expect(note.y - (panel.y + panel.height)).toBeGreaterThanOrEqual(20);
  });

  test("the system fit line comes before the test note, and its link is not browser blue", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await expect(page.getByText("This is an estimate.")).toBeVisible();
    const line = await page.getByText("System fit is not counted").boundingBox();
    const note = await page.getByText("This is an estimate.").boundingBox();
    if (line === null || note === null) throw new Error("the system fit line or the note is not drawn");
    expect(line.y + line.height).toBeLessThanOrEqual(note.y);
    const color = await page.getByRole("link", { name: "See System fit" }).evaluate((el) => getComputedStyle(el).color);
    expect(color).not.toBe("rgb(0, 0, 238)");
    expect(color).not.toBe("rgb(0, 0, 255)");
  });

  test("the system fit link is the site's link in light and dark, and 24 px or more high", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await expectSiteLink(page, page.getByRole("link", { name: "See System fit" }));
  });

  test("with nobody chosen the first thing to do sits at the top, over two empty courts, and the lane says one thing", async ({ page }) => {
    await page.goto(`${TRADE}?a=999999`);
    const idle = await page.getByText("Choose two teams, then tap a player.").first().boundingBox();
    const first = await page.getByRole("region", { name: "First team players" }).boundingBox();
    expect(idle).not.toBeNull();
    expect(first).not.toBeNull();
    if (idle === null || first === null) return;
    expect(idle.y).toBeLessThan(first.y);
    await expect(page.locator("[data-court]")).toHaveCount(2);
    // One reason under each team's Send button; the lane has no summary until both teams are chosen.
    await expect(page.getByText("Choose both teams first.").and(page.locator(":visible"))).toHaveCount(2);
    // The lane trays are hidden until both teams are chosen, so no empty box stands in the page.
    await expect(page.getByRole("list", { name: "To Second team" })).toHaveCount(0);
  });

  test("each lane tray says what to do for its side", async ({ page }) => {
    await page.goto(`${TRADE}?a=999999`);
    await page.getByRole("region", { name: "First team players" }).getByRole("button", { name: /^(Choose|Change) team$/ }).click();
    await page.getByRole("dialog", { name: "Choose the first team" }).getByText("Halvard Tides").click();
    await page.getByRole("region", { name: "Second team players" }).getByRole("button", { name: /^(Choose|Change) team$/ }).click();
    await page.getByRole("dialog", { name: "Choose the second team" }).getByText("Northfield Kestrels").click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Tap or drag a player from Halvard here.")).toBeVisible();
    await expect(page.getByRole("list", { name: "To Halvard" }).getByText("Tap or drag a player from Northfield here.")).toBeVisible();
  });

  test("the minutes sliders open for one team after the trade", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Change minutes" }).click();
    await expect(page.getByRole("slider", { name: /Minutes for/ }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: "Reset minutes" })).toBeVisible();
  });

  test("a broken link opens with what is valid and names what was left out", async ({ page }) => {
    await page.goto(`${TRADE}?a=999999&b=1`);
    const note = page.getByRole("region", { name: "Left out of the shared link" });
    await expect(note.getByText("The team is not in the data, so it was left out.")).toBeVisible();
  });

  test("the site's trade lab shows the change from the served files", async ({ page }) => {
    await serveFixtureData(page);
    await page.goto("/trade/?a=4&b=1&ao=133");
    await expect(page.getByRole("heading", { level: 1, name: "Halvard and Northfield trade" })).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard after the trade" })).toBeVisible();
    await expect(page.getByRole("region", { name: "Northfield after the trade" })).toBeVisible();
    await expect(page.getByText(/not connected/i)).toHaveCount(0);
  });

  for (const scheme of ["light", "dark"] as const) {
    test(`trade lab has no accessibility violations in ${scheme}`, async ({ page }) => {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(`${TRADE}?a=4&b=1&ao=133`);
      await expect(page.getByRole("region", { name: "Halvard after the trade" })).toBeVisible();
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations).toEqual([]);
    });
  }
});

interface PlayerLike {
  id: number;
  name: string;
  [field: string]: unknown;
}
interface RosterSlotLike {
  playerId: number;
  minutes: number;
}
interface TeamLike {
  id: number;
  roster: RosterSlotLike[];
}
interface TeamsDoc {
  teams: TeamLike[];
}
interface PlayersDoc {
  players: PlayerLike[];
}

const FIFTEEN = 15;

/**
 * Grows one team's roster to fifteen players for this test only: four invented reserves are added,
 * and the team's first player is named for the test. The fixture files on disk are not changed.
 * The reserves play no minutes and have no rating, so the roster keeps its total and the draws.
 */
function fifteenPlayerRoster(teams: TeamsDoc, players: PlayersDoc, teamId: number): void {
  const team = teams.teams.find((t) => t.id === teamId);
  if (team === undefined) throw new Error(`the fixture has no team ${teamId}`);
  const first = team.roster[0];
  const star = players.players.find((p) => p.id === first?.playerId);
  if (first === undefined || star === undefined) throw new Error("the team has no first player");
  star.name = "Giannis Antetokounmpo";
  let nextId = Math.max(...players.players.map((p) => p.id)) + 1;
  while (team.roster.length < FIFTEEN) {
    const template = team.roster[team.roster.length - 1] ?? first;
    // Unrated, as the data has it: no draw column, so the draw columns stay unique.
    players.players.push({ ...star, id: nextId, name: `Reserve ${nextId}`, draw: null, o: null, d: null, poss: null, usg: null, shot: null });
    // A reserve plays no minutes, so the roster still adds up to the team's 240.
    team.roster.push({ ...template, playerId: nextId, minutes: 0 });
    nextId += 1;
  }
}

/** Serves the fixture, with the team's roster grown to fifteen. Routes registered later answer first. */
async function serveFifteenPlayerRoster(page: Page, teamId: number): Promise<void> {
  const teams = JSON.parse(readFileSync(`${FIXTURE_DIR}teams.json`, "utf8")) as TeamsDoc;
  const players = JSON.parse(readFileSync(`${FIXTURE_DIR}players.json`, "utf8")) as PlayersDoc;
  // The season file the simulator reads for 2025-26 gets the same reserves, with the same ids.
  const season = JSON.parse(readFileSync(`${FIXTURE_DIR}seasons/2025-26.json`, "utf8")) as TeamsDoc;
  fifteenPlayerRoster(season, JSON.parse(readFileSync(`${FIXTURE_DIR}players.json`, "utf8")) as PlayersDoc, teamId);
  fifteenPlayerRoster(teams, players, teamId);
  await serveFixtureData(page);
  await page.route("**/data/seasons/2025-26.json", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(season) }),
  );
  await page.route("**/data/teams.json", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(teams) }),
  );
  await page.route("**/data/players.json", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(players) }),
  );
}

test.describe("fifteen players on the site", () => {
  test("the trade lab lists all fifteen players of a team, with a long name, at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await serveFifteenPlayerRoster(page, NORTHFIELD_ID);
    await page.goto(`/trade/?a=${HALVARD_ID}&b=${NORTHFIELD_ID}`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Send a player" }).click();
    const dialog = page.getByRole("dialog", { name: "Send a player from Northfield" });
    await expect(dialog.getByText("Giannis Antetokounmpo")).toBeVisible();
    await expect(dialog.getByText(/^Reserve \d+$/)).toHaveCount(FIFTEEN - 11);
    await expectNoSidewaysScroll(page);
  });

  test("the simulator shows a fifteen-player roster with a long name at 390px, with no sideways scroll", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await serveFifteenPlayerRoster(page, NORTHFIELD_ID);
    await page.goto(`/simulator/?h=${HALVARD_ID}&a=${NORTHFIELD_ID}`);
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
    await expect(page.getByText("Giannis Antetokounmpo").first()).toBeVisible();
    await expect(page.getByRole("button", { name: /^Reserve \d+, / })).toHaveCount(FIFTEEN - 11);
    await expectNoSidewaysScroll(page);
  });
});

const WIDTHS = [320, 768, 1024, 1920];
const GIANNIS = "Giannis Antetokounmpo";
const RETRY = "Retry";

test.describe("games pages: width, states and long rosters", () => {
  for (const width of WIDTHS) {
    test(`the simulator and the trade lab have no sideways scroll at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      for (const path of [SIMULATOR, TRADE]) {
        await page.goto(path);
        await expect(page.getByRole("button", { name: /^(Change|Choose) team$/ })).toHaveCount(2);
        await expectNoSidewaysScroll(page);
      }
    });
  }

  for (const width of [320, 390, 768, 1360]) {
    test(`with a result at ${width}px, both pages scroll no sideways and no mark runs over its numbers, with 33 players too`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(`${TRADE}?case=roster33&a=4&b=1&ao=133`);
      await expect(page.getByRole("region", { name: "Halvard after the trade", exact: true })).toBeVisible();
      await expectNoSidewaysScroll(page);
      await expectNoMarkOverlap(page);
      await page.goto(`${SIMULATOR}?case=roster33`);
      await playButton(page).click();
      await expect(page.getByRole("heading", { level: 2, name: /win chance$/ })).toBeVisible();
      await expectNoSidewaysScroll(page);
    });
  }

  test("the simulator says the files are loading, then shows the page", async ({ page }) => {
    await page.goto(`${SIMULATOR}?case=loading`);
    await expect(page.getByText("Loading the data")).toBeVisible();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
  });

  test("when the files fail, Retry loads the simulator", async ({ page }) => {
    await page.goto(`${SIMULATOR}?case=firstFails`);
    await page.getByRole("button", { name: RETRY }).click();
    await expect(page.getByRole("heading", { level: 1, name: "Halvard against Northfield" })).toBeVisible();
  });

  test("when the trade files fail, Retry loads the trade lab", async ({ page }) => {
    await page.goto(`${TRADE}?case=firstFails`);
    await page.getByRole("button", { name: RETRY }).click();
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(/Trade lab|trade$/);
  });

  test("an engine failure says so, and Retry asks again and shows the result", async ({ page }) => {
    await page.goto(`${SIMULATOR}?case=failed`);
    await playButton(page).click();
    await expect(page.getByRole("button", { name: RETRY })).toBeVisible();
    await page.getByRole("button", { name: RETRY }).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
  });

  test("a problem on the simulator names the team", async ({ page }) => {
    await page.goto(`${SIMULATOR}?case=problem`);
    await playButton(page).click();
    await expect(page.getByText("A team needs five players with minutes. Halvard has 3", { exact: false })).toBeVisible();
  });

  test("the simulator with a fifteen-player roster draws the result with a long name, at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto(`${SIMULATOR}?case=roster21`);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(page.getByText(GIANNIS).first()).toBeAttached();
    await expectNoSidewaysScroll(page);
  });

  test("a trade with a 33-player roster keeps the long name on the page, without sideways scroll at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto(`${TRADE}?case=roster33&a=4&b=1`);
    await expect(page.getByText(GIANNIS).first()).toBeAttached();
    // Halvard has 11 players in the data: the long name is one more, so 21 reserves make 33.
    await expect(page.getByRole("button", { name: /^Reserve \d+, / })).toHaveCount(33 - 11 - 1);
    await expectNoSidewaysScroll(page);
  });

  test("a trade's engine failure says so, and Retry asks again", async ({ page }) => {
    await page.goto(`${TRADE}?case=failed&a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(page.getByRole("button", { name: RETRY })).toBeVisible();
    await page.getByRole("button", { name: RETRY }).click();
    await expect(page.getByRole("region", { name: "Halvard after the trade" })).toBeVisible();
  });

  test("a trade problem names the team", async ({ page }) => {
    await page.goto(`${TRADE}?case=problem&a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(page.getByText("A team needs five players with minutes. Halvard has 3", { exact: false })).toBeVisible();
  });

  test("the trade lab says the files are loading, then shows the page", async ({ page }) => {
    await page.goto(`${TRADE}?case=loading`);
    await expect(page.getByText("Loading the data")).toBeVisible();
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(/Trade lab|trade$/);
  });
});

test.describe("trade lab fixes", () => {
  test("with one team chosen, Send a player is off and says why", async ({ page }) => {
    await page.goto(`${TRADE}?a=4`);
    const halvard = page.getByRole("region", { name: "Halvard players" });
    await expect(halvard.getByRole("button", { name: "Send a player" })).toBeDisabled();
    await expect(halvard.getByText("Choose both teams first.")).toBeVisible();
  });

  test("the summary line stays in view on a phone, and only it is sticky", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 800 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    const summary = page.getByText("1 to Northfield");
    await expect(summary).toBeVisible();
    expect(await summary.evaluate((el) => getComputedStyle(el).position)).toBe("sticky");
    // Scrolled 150px past where the summary sits, it must still be on screen, not scrolled away.
    const naturalTop = await summary.evaluate((el) => el.getBoundingClientRect().top + window.scrollY);
    await page.evaluate((y) => window.scrollTo(0, y + 150), naturalTop);
    await expect(summary).toBeInViewport();
    const tray = page.getByRole("list", { name: "To Northfield" });
    expect(await tray.evaluate((el) => getComputedStyle(el).position)).not.toBe("sticky");
  });

  test("from 1100px the summary line is hidden once a player is in the lane, and its line stays", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await expect(page.getByText("1 to Northfield")).toBeHidden();
    const line = await page.getByText("1 to Northfield").boundingBox();
    expect(line?.height ?? 0).toBeGreaterThan(0);
  });

  test("the hint is one line at 320px in every state, so the boards never move", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    const status = page.locator("p[data-lane]");
    const oneLine = () =>
      status.evaluate((el) => el.getBoundingClientRect().height <= parseFloat(getComputedStyle(el).lineHeight) + 1);
    // A broken team opens the lab with nobody chosen; a bare address opens with the first-visit teams.
    await page.goto(`${TRADE}?a=999999`);
    await expect(status).toBeVisible();
    expect(await oneLine(), "nobody chosen").toBe(true);
    await page.goto(`${TRADE}?a=4&b=1`);
    await expect(status).toHaveText("Tap or drag a player into the middle.");
    expect(await oneLine(), "two teams, lane empty").toBe(true);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(status).toHaveText("1 to Northfield");
    expect(await oneLine(), "one player in the lane").toBe(true);
  });

  test("the hint and the summary share one line, so the boards do not move when the first player is sent", async ({ page }) => {
    for (const width of [320, 390, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(`${TRADE}?a=4&b=1`);
      const before = await page.getByRole("region", { name: "Halvard players" }).boundingBox();
      await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
      await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
      await expect(page.locator("p[data-lane]")).toHaveText("1 to Northfield");
      const after = await page.getByRole("region", { name: "Halvard players" }).boundingBox();
      expect(after?.y).toBe(before?.y);
    }
  });

  test("the gap from the page head to the boards is under 72px and the status line sits 32px or less below the head", async ({ page }) => {
    for (const width of [390, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(`${TRADE}?a=4&b=1`);
      // The head is the page's header element, which includes its own bottom padding.
      const head = await page.locator("header", { has: page.getByRole("heading", { level: 1 }) }).boundingBox();
      const team = await page.getByRole("region", { name: "Halvard players" }).boundingBox();
      const status = await page.getByText("Tap or drag a player into the middle.").boundingBox();
      if (head === null || team === null || status === null) throw new Error("layout not found");
      const headBottom = head.y + head.height;
      expect(status.y - headBottom).toBeLessThanOrEqual(32);
      expect(team.y - headBottom).toBeLessThan(72);
    }
  });

  test("a change to the same two teams keeps the old result, dimmed, and says Numbers updated once after it", async ({ page }) => {
    await page.goto(`${TRADE}?case=slow&a=4&b=1&ao=133`);
    const old = page.getByRole("region", { name: "Halvard after the trade", exact: true });
    await expect(old).toBeVisible();
    // From here the fake clock runs the sample answer's 600 ms, so the test can look while it is pending.
    await page.clock.install({ time: new Date("2026-12-23T10:00:00Z") });
    await page.clock.pauseAt(new Date("2026-12-23T10:00:01Z"));
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Change minutes" }).click();
    await page.getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    // The kept answer's body is dimmed and marked busy until the new answer is ready.
    await expect(page.locator('[data-answer-body="true"]')).toHaveAttribute("aria-busy", "true");
    await expect(old).toBeVisible();
    // The sample answer takes 600 ms, under the 1,000 ms a question must take to be said as working out.
    await advanceClock(page, 500);
    await expect(page.getByRole("status").filter({ hasText: "Working out the new numbers" })).toHaveCount(0);
    await advanceUntil(page, async () => (await page.getByRole("status").filter({ hasText: "Numbers updated" }).count()) === 1);
    await expect(old).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "Numbers updated" })).toHaveCount(1);
  });

  test("a failed trade on a phone leaves only the normal section gap under Retry", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${TRADE}?case=failed&a=4&b=1&ao=133`);
    const retry = await page.getByRole("button", { name: "Retry" }).boundingBox();
    const note = await page.getByText("System fit is not counted").boundingBox();
    if (retry === null || note === null) throw new Error("failed state not shown");
    expect(note.y - (retry.y + retry.height)).toBeLessThanOrEqual(32);
  });

  test("the two result panels are the same width on a wide screen", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    const left = await page.getByRole("region", { name: "Halvard after the trade" }).boundingBox();
    const right = await page.getByRole("region", { name: "Northfield after the trade" }).boundingBox();
    expect(left?.width).toBeCloseTo(right?.width ?? 0, 0);
  });

  test("the trade's minutes open under their team, with a Reset minutes button first", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    const halvard = page.getByRole("region", { name: "Halvard players" });
    await halvard.getByRole("button", { name: "Change minutes" }).click();
    await expect(halvard.getByRole("button", { name: "Change minutes" })).toHaveAttribute("aria-expanded", "true");
    await expect(page.getByRole("heading", { level: 3, name: "Minutes for Halvard after the trade" })).toBeVisible();
  });

  test("the trade lab's Back brings the same trade back after a visit to the simulator", async ({ page }) => {
    await serveFixtureData(page);
    await page.goto("/trade/?a=4&b=1");
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toBeVisible();
    await page.getByRole("link", { name: "Simulator" }).first().click();
    await expect(page).toHaveURL(/\/simulator\//);
    await page.goBack();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toBeVisible();
  });
});

test.describe("trade lab reset is spoken", () => {
  test("Reset minutes says the minutes are back to the start", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    await page.getByRole("button", { name: "Reset minutes" }).click();
    await expect(page.getByRole("status").filter({ hasText: "Minutes are back to the start." })).toHaveCount(1);
  });
});

test.describe("before and after marks on a narrow screen", () => {
  for (const width of [320, 359]) {
      test(`no mark runs over its numbers with a result at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 800 });
      await page.goto(`${TRADE}?a=4&b=1&ao=133&bo=101,102`);
      await expect(page.getByRole("region", { name: "Halvard after the trade", exact: true })).toBeVisible();
      await expectNoMarkOverlap(page);
    });
  }
});

test.describe("trade lab history and links", () => {
  test("Back and then Forward bring the trade back as it was", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^Quincy Aldous, `) }).click();
    await page.getByRole("button", { name: "Put Quincy Aldous at the end of the lane to Northfield" }).click();
    await expect(page).toHaveURL(/ao=133/);
    await page.goBack();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toHaveCount(0);
    await page.goForward();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toBeVisible();
  });

  test("a link with hand-set minutes opens with them for the player on the team the player joins", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133&m=133:300`);  // tenths of a minute: 300 is 30
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    await expect(page.getByRole("slider", { name: "Minutes for Quincy Aldous" })).toHaveValue("30");
  });
});

test.describe("trade lab team picks are no undo step", () => {
  test("picking the team already chosen is not an undo step; one Undo takes back the send", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^Quincy Aldous, `) }).click();
    await page.getByRole("button", { name: "Put Quincy Aldous at the end of the lane to Northfield" }).click();
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Change team" }).click();
    await page.getByRole("dialog", { name: "Choose the first team" }).getByText("Halvard Tides").click();
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Quincy Aldous")).toHaveCount(0);
  });
});

test.describe("trade lab focus after Undo", () => {
  test("an Undo that switches itself off moves focus to Clear trade", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^Quincy Aldous, `) }).click();
    await page.getByRole("button", { name: `Put Quincy Aldous at the end of the lane to Northfield` }).click();
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByRole("button", { name: "Undo" })).toBeDisabled();
    await expect(page.getByRole("button", { name: "Clear trade" })).toBeFocused();
  });
});

test.describe("trade lab, extra incoming players", () => {
  test("a real two for one: two go out, one comes in, and the team that gets two names the one at 0 minutes", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^Quincy Aldous, `) }).click();
    await page.getByRole("button", { name: `Put Quincy Aldous at the end of the lane to Northfield` }).click();
    await page.getByRole("button", { name: /^Hugo Teague, / }).click();
    await page.getByRole("button", { name: /^Put Hugo Teague at the end of the lane to Northfield$/ }).click();
    await page.getByRole("button", { name: /^Dario Velasquez, / }).click();
    await page.getByRole("button", { name: /^Put Dario Velasquez at the end of the lane to Halvard$/ }).click();
    const lane = page.getByRole("list", { name: "To Northfield" });
    await expect(lane.getByText("Quincy Aldous")).toBeVisible();
    await expect(lane.getByText("Hugo Teague")).toBeVisible();
    await expect(page.getByRole("region", { name: "Northfield after the trade", exact: true }).getByText("Hugo Teague has 0 minutes here. Set them with Change minutes.")).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard after the trade", exact: true }).getByText(/has 0 minutes here/)).toHaveCount(0);
  });

  test("a team that gets two players for one names the one who plays 0 minutes, in its own panel only", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133&bo=101,102`);
    await expect(page.getByRole("region", { name: "Halvard after the trade", exact: true }).getByText("Pell Ostrander has 0 minutes here. Set them with Change minutes.")).toBeVisible();
    await expect(page.getByRole("region", { name: "Northfield after the trade", exact: true }).getByText(/has 0 minutes here/)).toHaveCount(0);
  });
});

test.describe("trade lab moves", () => {
  const ALDOUS = "Quincy Aldous";
  const SLIDER = `Minutes for ${ALDOUS}`;
  const LANE_TO_B = "To Northfield";
  const SEND_TO_LANE = `Put ${ALDOUS} at the end of the lane to Northfield`;
  const BACK_HOME = `Put ${ALDOUS} at the end of the bench of Halvard`;

  test("a player tapped into the lane goes back home when tapped into the bench", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).click();
    await page.getByRole("button", { name: SEND_TO_LANE }).click();
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toBeVisible();
    await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).click();
    await page.getByRole("button", { name: BACK_HOME }).click();
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toHaveCount(0);
    await expect(page.getByRole("list", { name: "Halvard bench" }).getByText(ALDOUS)).toBeVisible();
  });

  test("the same trip works from the keyboard alone: Tab to each control, arrows and Enter", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await tabTo(page, page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }));
    await page.keyboard.press("Enter");
    await tabTo(page, page.getByRole("button", { name: SEND_TO_LANE }));
    await page.keyboard.press("Enter");
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toBeVisible();
    await tabTo(page, page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }));
    await page.keyboard.press("Enter");
    const slider = page.getByRole("slider", { name: SLIDER });
    await tabTo(page, slider);
    const before = Number(await slider.inputValue());
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => Number(await slider.inputValue())).toBeGreaterThan(before);
    await tabTo(page, page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }));
    await page.keyboard.press("Enter");
    await tabTo(page, page.getByRole("button", { name: BACK_HOME }));
    await page.keyboard.press("Enter");
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toHaveCount(0);
  });

  test("two players sent to one team both sit in its lane", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).click();
    await page.getByRole("button", { name: SEND_TO_LANE }).click();
    await page.getByRole("button", { name: /Doyle, / }).click();
    await page.getByRole("button", { name: /^Put .*Doyle at the end of the lane to Northfield$/ }).click();
    const lane = page.getByRole("list", { name: LANE_TO_B });
    await expect(lane.getByText(ALDOUS)).toBeVisible();
    await expect(lane.getByText("Frankie Doyle")).toBeVisible();
  });

  test("one real mouse drag sends a player into the lane", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1`);
    const from = await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).boundingBox();
    const to = await page.getByRole("list", { name: LANE_TO_B }).boundingBox();
    if (from === null || to === null) throw new Error("drag points not found");
    await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2);
    await page.mouse.down();
    await page.mouse.move(to.x + to.width / 2, to.y + to.height / 2, { steps: 12 });
    await page.mouse.up();
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toBeVisible();
  });

  test("Clear trade empties the lane and keeps the two teams", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toBeVisible();
    await page.getByRole("button", { name: "Clear trade" }).click();
    await expect(page.getByRole("list", { name: LANE_TO_B }).getByText(ALDOUS)).toHaveCount(0);
    await expect(page.getByRole("heading", { level: 1, name: "Halvard and Northfield trade" })).toBeVisible();
  });


  test("a player's minutes after coming back home are the engine's again, read from the page", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Change minutes" }).click();
    const home = await page.getByRole("slider", { name: SLIDER }).inputValue();
    await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).click();
    await page.getByRole("button", { name: SEND_TO_LANE }).click();
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    const slider = page.getByRole("slider", { name: SLIDER });
    await slider.focus();
    await page.keyboard.press("ArrowLeft");
    await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).click();
    await page.getByRole("button", { name: BACK_HOME }).click();
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Change minutes" }).click();
    await expect(page.getByRole("slider", { name: SLIDER })).toHaveValue(home);
  });

  test("a late answer for a trade the page has left is not shown", async ({ page }) => {
    await page.goto(`${TRADE}?case=slow&a=4&b=1`);
    await page.getByRole("button", { name: new RegExp(`^${ALDOUS}, `) }).click();
    await page.getByRole("button", { name: SEND_TO_LANE }).click();
    await page.getByRole("button", { name: "Undo" }).click();
    await page.waitForTimeout(1200);
    await expect(page.getByRole("region", { name: "Halvard after the trade", exact: true })).toHaveCount(0);
  });

  test("a minutes slider dragged with the mouse moves ten or more ticks; one undo brings every number back", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    const list = page.getByRole("region", { name: "Minutes for Northfield after the trade" });
    const slider = page.getByRole("slider", { name: SLIDER });
    const answer = page.getByRole("region", { name: "Halvard after the trade", exact: true });
    const readValues = () => sliderValues(list);
    const valuesBefore = await readValues();
    const answerBefore = (await answer.textContent()) ?? "";
    const before = Number(await slider.inputValue());
    // The native input is visually hidden inside the visible thumb, and the thumb sits in the track.
    const thumbEl = slider.locator("xpath=../..");
    await thumbEl.scrollIntoViewIfNeeded();
    const thumb = await thumbEl.boundingBox();
    const track = await thumbEl.locator("..").boundingBox();
    if (thumb === null || track === null) throw new Error("the slider has no box");
    const y = thumb.y + thumb.height / 2;
    await page.mouse.move(thumb.x + thumb.width / 2, y);
    await page.mouse.down();
    await page.mouse.move(track.x + track.width * 0.9, y, { steps: 20 });
    await page.mouse.up();
    const after = Number(await slider.inputValue());
    expect(Math.abs(after - before), `from ${before} to ${after}`).toBeGreaterThanOrEqual(1);
    await expect(page.getByRole("group", { name: SLIDER }).locator("output")).toHaveText(after.toFixed(1));
    await expect(answer).not.toHaveText(answerBefore);
    await expect(page.getByRole("button", { name: "Undo" })).toBeEnabled();
    await page.getByRole("button", { name: "Undo" }).click();
    await expect.poll(readValues).toEqual(valuesBefore);
    expect(Number(await slider.inputValue())).toBe(before);
    await expect(answer).toHaveText(answerBefore);
    await expect(page.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

  test("Reset minutes brings every minute back, and one Undo brings back the changes it cleared", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    const list = page.getByRole("region", { name: "Minutes for Northfield after the trade" });
    const readValues = () => sliderValues(list);
    const engine = await readValues();
    const aldous = page.getByRole("slider", { name: SLIDER });
    const others = list.getByRole("slider", { name: /^Minutes for (?!Quincy Aldous$)/ });
    await aldous.focus();
    await page.keyboard.press("ArrowRight");
    await others.first().focus();
    await page.keyboard.press("ArrowLeft");
    await expect.poll(readValues).not.toEqual(engine);
    const changed = await readValues();
    await page.getByRole("button", { name: "Reset minutes" }).first().click();
    await expect.poll(readValues).toEqual(engine);
    await page.getByRole("button", { name: "Undo" }).click();
    await expect.poll(readValues).toEqual(changed);
    await expect(page.getByRole("button", { name: "Undo" })).toBeEnabled();
  });

  test("a drag that ends where it began leaves Undo off", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1&ao=133`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    const slider = page.getByRole("slider", { name: SLIDER });
    const before = await slider.inputValue();
    const thumbEl = slider.locator("xpath=../..");
    await thumbEl.scrollIntoViewIfNeeded();
    const thumb = await thumbEl.boundingBox();
    if (thumb === null) throw new Error("the slider has no box");
    const x = thumb.x + thumb.width / 2;
    const y = thumb.y + thumb.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + 40, y, { steps: 8 });
    await page.mouse.move(x, y, { steps: 8 });
    await page.mouse.up();
    await expect(slider).toHaveValue(before);
    await expect(page.getByRole("button", { name: "Undo" })).toBeDisabled();
  });

});

test.describe("simulator late answers", () => {
  // The slow case answers after 600 ms. The question was asked before the swap, so the answer
  // that arrives later is the old result: it names the teams that played, dimmed, never the new ones.
  test("Play again after a change of team shows no old number under the new title", async ({ page }) => {
    await page.goto("/parts/simulator/?case=slow");
    await playButton(page).click();
    await expect(page.getByRole("heading", { level: 2, name: "Halvard win chance" })).toBeVisible();
    const home = sideRegion(page, "Home");
    await home.getByRole("button", { name: "Change team" }).click();
    const dialog = page.getByRole("dialog", { name: "Choose a team, home" });
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Tides/ }).click();
    await page.getByRole("button", { name: "Play again" }).click();
    // The new question is still working out (the slow case waits 600 ms): no result may be on screen under
    // the new title, since its numbers would be the old team's.
    expect(await page.getByRole("heading", { level: 2, name: "Halvard 2012-13 win chance" }).count()).toBe(0);
    expect(await page.getByRole("heading", { level: 2, name: "Halvard win chance" }).count()).toBe(0);
    await expect(page.getByRole("heading", { level: 2, name: "Halvard 2012-13 win chance" })).toBeVisible();
  });

  test("an answer that arrives after the sides were swapped names the teams that played it", async ({ page }) => {
    await page.goto("/parts/simulator/?case=slow");
    await playButton(page).click();
    await page.getByRole("button", { name: "Swap home and away" }).click();
    await expect(page.getByRole("heading", { level: 2, name: "Halvard win chance" })).toBeVisible();
    await expect(page.getByRole("heading", { level: 2, name: "Northfield win chance" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Play again" })).toBeVisible();
  });
});


// The shared case: Quincy Aldous and Hugo Teague, Halvard players, also stand on Northfield's list
// (teams 4 then 1), so each counts for Northfield only.
const SHARED_CASE = "case=shared";
const QUINCY = "Quincy Aldous";
const SHARED_LINE =
  "2 players played for both teams in 2025-26. Each counts only for the later one: Northfield has Quincy Aldous and Hugo Teague.";

test.describe("a player on both teams", () => {
  test("the trade lab opens from a link with the line, the player on Northfield only, and full courts", async ({ page }) => {
    await page.goto(`${TRADE}?${SHARED_CASE}&a=${HALVARD_ID}&b=${NORTHFIELD_ID}`);
    await expect(page.getByText(SHARED_LINE)).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard players" }).getByText(QUINCY)).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Northfield players" }).getByText(QUINCY).first()).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: /, empty$/ })).toHaveCount(0);
  });

  test("picking the two teams by hand gives the same lab, with the line and the player on Northfield only", async ({ page }) => {
    // A broken team opens the lab with nobody chosen, as this test needs.
    await page.goto(`${TRADE}?${SHARED_CASE}&a=999999`);
    await page.getByRole("region", { name: "First team players" }).getByRole("button", { name: /^(Choose|Change) team$/ }).click();
    await page.getByRole("dialog", { name: "Choose the first team" }).getByText("Halvard Tides").click();
    await page.getByRole("region", { name: "Second team players" }).getByRole("button", { name: /^(Choose|Change) team$/ }).click();
    await page.getByRole("dialog", { name: "Choose the second team" }).getByText("Northfield Kestrels").click();
    await expect(page.getByText(SHARED_LINE)).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard players" }).getByText(QUINCY)).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Northfield players" }).getByText(QUINCY).first()).toBeVisible();
  });

  test("a trade from Halvard to a sharing pair works, and Undo takes it back", async ({ page }) => {
    await page.goto(`${TRADE}?${SHARED_CASE}&a=${HALVARD_ID}&b=${NORTHFIELD_ID}`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Ines Varga").click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Ines Varga")).toBeVisible();
    await expect(page.getByRole("region", { name: "Northfield after the trade" })).toBeVisible();
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByRole("list", { name: "To Northfield" }).getByText("Ines Varga")).toHaveCount(0);
  });

  test("a shared player can be sent from the team that keeps the player, and both teams get a result", async ({ page }) => {
    await page.goto(`${TRADE}?${SHARED_CASE}&a=${HALVARD_ID}&b=${NORTHFIELD_ID}`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Send a player" }).click();
    const choice = page.getByRole("dialog", { name: "Send a player from Northfield" }).getByText(QUINCY);
    await stillBox(choice);
    await choice.click();
    await expect(page.getByRole("list", { name: "To Halvard" }).getByText(QUINCY)).toBeVisible();
    await expect(page.getByRole("region", { name: "Halvard after the trade", exact: true })).toBeVisible();
    await expect(page.getByRole("region", { name: "Northfield after the trade", exact: true })).toBeVisible();
  });
});

test.describe("trade lab minutes and Undo", () => {
  test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("region", { name: "Northfield players" }).getByRole("button", { name: "Change minutes" }).click();
    await expect(sliderOf(page, "Dario Velasquez")).toBeVisible();
  });

  const sliderOf = (page: Page, name: string) => page.getByRole("slider", { name: `Minutes for ${name}` });
  const undoButton = (page: Page) => page.getByRole("button", { name: "Undo" });

  /** Every slider's minutes on the open team, in the order of the page. They always add up to 240.0. */
  async function minutesOf(page: Page): Promise<number[]> {
    const values = await sliderValues(page.getByRole("region", { name: "Minutes for Northfield after the trade" }));
    const minutes = values.map(Number);
    expect(minutes.reduce((sum, value) => sum + value, 0)).toBeCloseTo(240, 6);
    return minutes;
  }

  /** Moves a slider as assistive technology does: input events only, with no press and no drag end. */
  async function moveByInput(slider: Locator, values: readonly number[]): Promise<void> {
    for (const value of values) {
      await slider.evaluate((el, next) => {
        // React listens for a value it did not set itself, so the native setter is used.
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(el, String(next));
        el.dispatchEvent(new Event("input", { bubbles: true }));
      }, value);
      await expect(slider).toHaveValue(String(value));
    }
  }

  async function pressKeys(page: Page, slider: Locator, key: string, times: number): Promise<void> {
    await slider.focus();
    for (let i = 0; i < times; i += 1) await page.keyboard.press(key);
  }

  /** Drags a slider's thumb `by` pixels with the real mouse. */
  async function dragThumb(page: Page, slider: Locator, by: number): Promise<void> {
    // The native input is visually hidden inside the visible thumb.
    const thumb = slider.locator("xpath=../..");
    const box = await stillBox(thumb);
    const x = box.x + box.width / 2;
    const y = box.y + box.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + by, y, { steps: 10 });
    await page.mouse.up();
  }

  /** Presses Undo once for each state, newest first, and checks that each press brings that one back. */
  async function expectUndoSteps(page: Page, states: readonly number[][]): Promise<void> {
    for (const state of states) {
      await expect(undoButton(page)).toBeEnabled();
      await undoButton(page).click();
      await expect.poll(() => minutesOf(page)).toEqual(state);
    }
    await expect(undoButton(page)).toBeDisabled();
    // The button that was pressed is off now, so the focus moves on.
    await expect(page.getByRole("button", { name: "Clear trade" })).toBeFocused();
  }

  test("two sliders moved with no drag end are two undo steps, and Undo is on at once", async ({ page }) => {
    const start = await minutesOf(page);
    await moveByInput(sliderOf(page, "Dario Velasquez"), [20, 22, 24.5]);
    await expect(undoButton(page)).toBeEnabled();
    const first = await minutesOf(page);
    await moveByInput(sliderOf(page, "Pell Ostrander"), [12, 10.5]);
    expect(await minutesOf(page)).not.toEqual(first);
    await expectUndoSteps(page, [first, start]);
  });

  test("Undo of the only change, still open, moves the focus on as any last Undo does", async ({ page }) => {
    const start = await minutesOf(page);
    await moveByInput(sliderOf(page, "Dario Velasquez"), [20]);
    await expectUndoSteps(page, [start]);
  });

  test("a slider moved with no drag end is kept when another one is dragged", async ({ page }) => {
    const start = await minutesOf(page);
    await moveByInput(sliderOf(page, "Dario Velasquez"), [20]);
    const first = await minutesOf(page);
    await dragThumb(page, sliderOf(page, "Pell Ostrander"), -40);
    expect(await minutesOf(page)).not.toEqual(first);
    await expectUndoSteps(page, [first, start]);
  });

  test("with a send in between, Undo takes the changes back in the order they were made", async ({ page }) => {
    const lane = page.getByRole("list", { name: "To Northfield" });
    const start = await minutesOf(page);
    await moveByInput(sliderOf(page, "Dario Velasquez"), [20]);
    const first = await minutesOf(page);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    const choice = page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Ines Varga");
    await stillBox(choice);
    await choice.click();
    await expect(lane.getByText("Ines Varga")).toBeVisible();
    const sent = await minutesOf(page);
    await moveByInput(sliderOf(page, "Pell Ostrander"), [10]);
    await undoButton(page).click();
    await expect.poll(() => minutesOf(page)).toEqual(sent);
    await expect(lane.getByText("Ines Varga")).toBeVisible();
    await undoButton(page).click();
    await expect(lane.getByText("Ines Varga")).toHaveCount(0);
    expect(await minutesOf(page)).toEqual(first);
    await expectUndoSteps(page, [start]);
  });

  test("keys on one slider and a mouse drag on another are two undo steps", async ({ page }) => {
    const start = await minutesOf(page);
    await pressKeys(page, sliderOf(page, "Dario Velasquez"), "ArrowRight", 3);
    const keyed = await minutesOf(page);
    await dragThumb(page, sliderOf(page, "Pell Ostrander"), -40);
    expect(await minutesOf(page)).not.toEqual(keyed);
    await expectUndoSteps(page, [keyed, start]);
  });

  test("keys, a drag and keys again on one slider are three undo steps", async ({ page }) => {
    const slider = sliderOf(page, "Dario Velasquez");
    const start = await minutesOf(page);
    await pressKeys(page, slider, "ArrowLeft", 4);
    const keyed = await minutesOf(page);
    await dragThumb(page, slider, -60);
    const dragged = await minutesOf(page);
    expect(dragged).not.toEqual(keyed);
    await pressKeys(page, slider, "ArrowLeft", 2);
    expect(await minutesOf(page)).not.toEqual(dragged);
    await expectUndoSteps(page, [dragged, keyed, start]);
  });

  test("ten presses of an arrow key are one undo step", async ({ page }) => {
    const slider = sliderOf(page, "Dario Velasquez");
    const start = await minutesOf(page);
    const before = Number(await slider.inputValue());
    await pressKeys(page, slider, "ArrowLeft", 10);
    await expect.poll(async () => Number(await slider.inputValue())).toBeCloseTo(before - 1, 6);
    await expectUndoSteps(page, [start]);
  });

  test("leaving a slider closes its run of keys, so coming back to it starts another step", async ({ page }) => {
    const slider = sliderOf(page, "Dario Velasquez");
    const start = await minutesOf(page);
    await pressKeys(page, slider, "ArrowLeft", 3);
    const first = await minutesOf(page);
    await page.keyboard.press("Tab");
    await page.keyboard.press("Shift+Tab");
    await expect(slider).toBeFocused();
    await page.keyboard.press("ArrowLeft");
    await page.keyboard.press("ArrowLeft");
    expect(await minutesOf(page)).not.toEqual(first);
    await expectUndoSteps(page, [first, start]);
  });

  test("a press on the track that goes on as a drag is one undo step, on a slider that has the focus or not", async ({ page }) => {
    const start = await minutesOf(page);
    await sliderOf(page, "Pell Ostrander").focus();
    const states = [start];
    for (const name of ["Pell Ostrander", "Dario Velasquez"]) {
      // The input sits in the thumb, and the thumb in the track.
      const track = await stillBox(sliderOf(page, name).locator("xpath=../../.."));
      const y = track.y + track.height / 2;
      await page.mouse.move(track.x + track.width * 0.2, y);
      await page.mouse.down();
      await page.mouse.move(track.x + track.width * 0.35, y, { steps: 8 });
      await page.mouse.up();
      states.unshift(await minutesOf(page));
    }
    await expectUndoSteps(page, states.slice(1));
  });
});

test.describe("simulator focus after a Play again with no result", () => {
  for (const [ending, sign] of [
    ["secondFails", "Retry"],
    ["secondProblem", "A team needs five players"],
  ] as const) {
    test(`a later Play leaves the focus on Play when the Play again ended in ${ending}`, async ({ page }) => {
      await page.goto(`${SIMULATOR}?case=${ending}`);
      await playButton(page).click();
      await expect(page.getByRole("heading", { level: 2, name: /win chance$/ })).toBeVisible();
      await page.getByRole("button", { name: "Swap home and away" }).click();
      await page.getByRole("button", { name: "Play again" }).click();
      await expect(page.getByText(sign).first()).toBeVisible();
      await page.getByRole("button", { name: "Swap home and away" }).click();
      await playButton(page).click();
      await expect(page.getByRole("heading", { level: 2, name: /win chance$/ })).toBeVisible();
      await expect(playButton(page)).toBeFocused();
    });
  }
});

/** The site's link: ink and underlined in both schemes, with a hit area at least 24 px high. */
async function expectSiteLink(page: Page, link: Locator): Promise<void> {
  for (const [scheme, ink] of [
    ["light", "rgb(13, 21, 38)"],
    ["dark", "rgb(233, 237, 244)"],
  ] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    const style = await link.evaluate((el) => {
      const computed = getComputedStyle(el);
      return { color: computed.color, decoration: computed.textDecorationLine };
    });
    expect(style.color, `link colour in ${scheme}`).toBe(ink);
    expect(style.decoration, `link underline in ${scheme}`).toContain("underline");
    expect((await link.boundingBox())?.height ?? 0, `link height in ${scheme}`).toBeGreaterThanOrEqual(24);
  }
}

/** The estimate line's rating sentence: the season is read from the files, so only its shape is fixed. */
const RATING_FROM = /One rating covers all of a player's seasons since \d{4}-\d{2}\. Age is not counted\./;
const RANGE_SENTENCE = "The range covers how sure the ratings are and how far past projections missed.";

test.describe("last wording, games pages", () => {
  test("the trade lab says how good each team should be, the range, and from which season the rating runs", async ({ page }) => {
    await page.goto(`${TRADE}?a=4&b=1`);
    await page.getByRole("region", { name: "Halvard players" }).getByRole("button", { name: "Send a player" }).click();
    await page.getByRole("dialog", { name: "Send a player from Halvard" }).getByText("Quincy Aldous").click();
    await expect(page.getByRole("region", { name: "Halvard after the trade" })).toBeVisible();
    await expect(page.getByText(/^How good each team should be from here, not how it did in \d{4}-\d{2}\./)).toBeVisible();
    await expect(page.getByText(RANGE_SENTENCE)).toBeVisible();
    await expect(page.getByText(RATING_FROM).first()).toBeVisible();
  });

  test("the simulator's estimate line carries the rating's first season", async ({ page }) => {
    await page.goto(SIMULATOR);
    await playButton(page).click();
    await expect(resultHeading(page, "Halvard win chance")).toBeVisible();
    await expect(page.getByText(RATING_FROM).first()).toBeVisible();
  });
});
