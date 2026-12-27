import AxeBuilder from "@axe-core/playwright";
import { type Locator, type Page, expect, test } from "@playwright/test";

import { useFixtureData } from "./data";
import { expectNoSidewaysScroll } from "./helpers";
import teamsFile from "../fixtures/data/teams.json" with { type: "json" };

/** The change in net rating's words: the figure in words for a change, or the line for no change. */
const RESULT = /^(Better|Worse) by |^No change, likely/;
const TEAM = "/parts/team/";
const SWAP = "/parts/swap/";
const WIDTHS = [320, 390, 768, 1024, 1360, 1920];

const buttonNamed = (page: Page, name: string) => page.getByRole("button", { name, exact: true });
/** The page title: the team's city and season. The fixture teams are made up, so only the shape is checked. */
const titleHeading = (page: Page) => page.getByRole("heading", { level: 1, name: /, 2025-26$/ });

/** The figures in a text, as a list: a change of team name alone is not a change of figures. */
function numbersIn(text: string | null): string[] {
  return text?.match(/[+\u2212-]?\d+(?:\.\d+)?/g) ?? [];
}

/** Waits until the team answer is drawn: its hero figure's label is on the page. */
async function waitForRating(page: Page): Promise<void> {
  await expect(page.getByText("Projected net rating, points per 100 possessions")).toBeVisible();
}

test.describe("team builder, sample numbers", () => {
  test("opens on the best team of the newest season, with its sample banner", async ({ page }) => {
    await page.goto(TEAM);
    await expect(titleHeading(page)).toBeVisible();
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
    // Both are off on the real roster, so one sentence says why both are off.
    await expect(page.getByText("Nothing to take back, and the team is already its real roster.")).toBeVisible();
    await expect(buttonNamed(page, "Reset team")).toBeDisabled();
  });

  test("a minutes change is one undo step, and Undo takes it back", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const list = page.getByRole("list", { name: "Players on the team" });
    const firstSlider = list.getByRole("slider").first();
    const shown = list.locator("output").first();
    const before = await shown.textContent();
    await firstSlider.focus();
    await page.keyboard.press("ArrowRight");
    await expect(page.getByText("Everyone else shares the difference, so the team stays at 240.")).toBeVisible();
    await expect(buttonNamed(page, "Undo")).toBeEnabled();
    await buttonNamed(page, "Undo").click();
    await expect(list.locator("output").first()).toHaveText(before ?? "");
  });

  test("the picker says a player on the team is already there", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Add player").click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await dialog.getByRole("searchbox").fill("Quincy");
    await expect(dialog.getByText("already on this team").first()).toBeVisible();
    await expect(dialog.getByRole("option", { name: /Quincy Aldous/ })).toBeDisabled();
  });

  test("the players table names the rating's gaps in words", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await expect(page.getByRole("table")).toBeVisible();
    await expect(page.getByText("No rating, counted as 0").first()).toBeVisible();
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

  test("every control is at least 40 pixels high, and 44 on a phone", async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto(TEAM);
    await waitForRating(page);
    const heights = await page
      .getByRole("button")
      .evaluateAll((buttons) => buttons.map((b) => b.getBoundingClientRect().height));
    const minimum = testInfo.project.name === "phone" ? 44 : 40;
    for (const height of heights) expect(height).toBeGreaterThanOrEqual(minimum);
  });
});

test("the rule under the five line is as wide as the rule above the offence and defence figures, at 1360px", async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 850 });
  await page.goto(TEAM);
  await waitForRating(page);
  const five = page.locator("p", { hasText: "The five on the floor" });
  const upper = await five.evaluate((el) => {
    const box = el.previousElementSibling?.getBoundingClientRect();
    return box === undefined ? null : box.right;
  });
  const lower = await five.boundingBox();
  if (upper === null || lower === null) throw new Error("the rules are not drawn");
  expect(lower.x + lower.width).toBeCloseTo(upper, 0);
});

for (const width of [508, 1188]) {
  test(`the two side figures' range lines start at the same height, at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(TEAM);
    await waitForRating(page);
    const figures = page.locator('[data-size="side"]');
    await expect(figures).toHaveCount(2);
    // The range is the last span of the number row. Its offset from its own figure's top is compared,
    // because at a narrow width the two figures stack and their tops differ by a whole figure.
    const tops = await figures.evaluateAll((els) =>
      els.map((el) => {
        const range = el.querySelectorAll("p")[1]?.querySelector("span:last-child");
        return range === undefined || range === null
          ? null
          : range.getBoundingClientRect().top - el.getBoundingClientRect().top;
      }),
    );
    const [first, second] = tops;
    if (first === null || first === undefined || second === null || second === undefined) {
      throw new Error("the range lines are not drawn");
    }
    expect(Math.abs(first - second)).toBeLessThanOrEqual(1);
  });
}

test.describe("team builder, the real route", () => {
  test("opens on a team with its projected net rating from the served files", async ({ page }) => {
    await useFixtureData(page);
    await page.goto("/");
    await expect(page.getByText("Projected net rating, points per 100 possessions")).toBeVisible();
    await expect(page.getByText(/not connected/i)).toHaveCount(0);
    await expect(titleHeading(page)).toBeVisible();
  });
});

/** Waits until the change in net rating is drawn, whatever it shows. Use it only where nothing is asked. */
/** Records every text a live region (role status or aria-live) takes on, one entry per change. */
const RECORD_LIVE = `(() => {
  const log = [];
  window.__live = log;
  const seen = new WeakMap();
  const scan = () => {
    for (const el of document.querySelectorAll('[role="status"], [aria-live]')) {
      const text = (el.textContent ?? "").trim();
      if (text !== "" && seen.get(el) !== text) log.push(text);
      seen.set(el, text);
    }
  };
  new MutationObserver(scan).observe(document, { subtree: true, childList: true, characterData: true });
})();`;

/** The live texts the page has spoken so far, in order. */
async function spokenLive(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as unknown as { __live: string[] }).__live.filter((t) => t.startsWith("Numbers updated")));
}

/** How many update texts have been spoken so far. */
async function spokenNumbers(page: Page): Promise<number> {
  return (await spokenLive(page)).length;
}

async function waitForPanel(page: Page): Promise<void> {
  await expect(page.getByRole("region", { name: "Change in net rating" })).toBeVisible();
}

/** Takes the first player on the board out, then brings in the first player not already on the team. */
async function swapOneIn(page: Page): Promise<void> {
  await page.getByRole("group", { name: "Team on the board" }).getByRole("button", { name: /Tap to take out\.$/ }).first().click();
  await page.getByRole("button", { name: /^Coming in/ }).click();
  await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" }).first().click();
}

/**
 * Runs `ask`, then waits for a NEW finished answer in the change in net rating: its text must differ
 * from the text before `ask`, and the panel must not be busy. Fails when `ask` changes nothing, so a
 * test cannot pass on the answer it already had.
 */
async function waitForChange(page: Page, ask: () => Promise<void>, timeout = 5000): Promise<void> {
  const region = page.getByRole("region", { name: "Change in net rating" });
  const before = (await region.textContent()) ?? "";
  await ask();
  await expect(region).not.toHaveText(before, { timeout });
  await expect(region).not.toHaveAttribute("aria-busy", "true", { timeout });
}

/** Presses Tab until the target has focus. Fails after `limit` presses rather than walking on forever. */
async function tabTo(page: Page, target: Locator, limit = 80): Promise<void> {
  const focused = () => target.evaluate((el) => el === document.activeElement);
  for (let i = 0; i < limit; i++) {
    if (await focused()) return;
    await page.keyboard.press("Tab");
  }
  throw new Error("the target never took focus by Tab");
}

test.describe("keyboard only, from the top to the result", () => {
  test("team builder: open minutes, move one by keyboard, take it back, and the rating is there", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    await tabTo(page, buttonNamed(page, "Change minutes"));
    await page.keyboard.press("Enter");
    const thumb = page.getByRole("slider", { name: /^Minutes for / }).first();
    await tabTo(page, thumb);
    await page.keyboard.press("ArrowRight");
    await expect(page.getByRole("button", { name: "Undo", exact: true })).toBeEnabled();
    await tabTo(page, buttonNamed(page, "Undo"));
    await page.keyboard.press("Enter");
    await expect(page.getByText("Took back the last change.").first()).toBeVisible();
    await expect(page.getByText("Projected net rating, points per 100 possessions")).toBeVisible();
  });

  test("team builder: remove two players in a row by keyboard, and the list is one shorter each time", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    await tabTo(page, buttonNamed(page, "Change minutes"));
    await page.keyboard.press("Enter");
    const rows = page.getByRole("list", { name: "Players on the team" }).getByRole("listitem");
    const start = await rows.count();
    for (const left of [start - 1, start - 2]) {
      await tabTo(page, page.getByRole("button", { name: /^Remove / }).first());
      await page.keyboard.press("Enter");
      await expect(rows).toHaveCount(left);
    }
  });

  test("player swap: pick who goes out and who comes in, and keep it, all by keyboard", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(SWAP);
    await waitForPanel(page);
    await tabTo(page, page.getByRole("group", { name: "Team on the board" }).getByRole("button", { name: /Tap to take out\.$/ }).first());
    await page.keyboard.press("Enter");
    await expect(page.getByText("Going out")).toBeVisible();
    await tabTo(page, page.getByRole("button", { name: /^Coming in/ }));
    await page.keyboard.press("Enter");
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await tabTo(page, dialog.getByRole("option").filter({ hasNotText: "already on this team" }).first());
    await page.keyboard.press("Enter");
    await expect(page.getByText(/^(Better|Worse) by |^No change, likely/).first()).toBeVisible();
    await tabTo(page, buttonNamed(page, "Keep this swap"));
    await page.keyboard.press("Enter");
    await expect(page.getByText("is on the team now.")).toBeVisible();
    const said = (await page.getByText("is on the team now.").textContent()) ?? "";
    await expect(magnetNamed(teamBoard(page), said.replace(" is on the team now.", ""))).toHaveCount(1);
  });
});

test.describe("the status line under Undo", () => {
  test("reserves one line, so the note below Undo sits close to it", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    const undo = await buttonNamed(page, "Undo").boundingBox();
    const note = await page.getByText("Minutes decide the rating.").boundingBox();
    expect(undo && note).toBeTruthy();
    if (undo === null || note === null) return;
    // The status is one line (about 23px) between two gaps of 8 and 12px.
    expect(note.y - (undo.y + undo.height), "one line for the status, and no more").toBeLessThanOrEqual(44);
  });
});

test.describe("spacing between the tool and its note", () => {
  test("the test note sits a section below the players table, not against it", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    const players = await page.getByRole("region", { name: "Players" }).boundingBox();
    const note = await page.locator("aside", { hasText: "This is an estimate." }).boundingBox();
    expect(players && note).toBeTruthy();
    if (players === null || note === null) return;
    const gap = note.y - (players.y + players.height);
    expect(gap, "the gap is the section gap, space-8").toBeGreaterThanOrEqual(30);
  });
});

test.describe("page head on a phone", () => {
  test("at 320px the main action has a row of its own and the quiet ones share the row above, one line each", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 640 });
    await page.goto(TEAM);
    await waitForRating(page);
    const change = await buttonNamed(page, "Change team").boundingBox();
    const copy = await buttonNamed(page, "Copy link").boundingBox();
    const main = await buttonNamed(page, "Add player").boundingBox();
    expect(change && copy && main).toBeTruthy();
    if (change === null || copy === null || main === null) return;
    expect(change.y, "the quiet buttons share a row").toBeCloseTo(copy.y, 0);
    expect(main.y, "the main button starts below the quiet row").toBeGreaterThanOrEqual(change.y + change.height - 0.5);
    expect(main.width, "the main button takes the full width").toBeGreaterThan(280);
    expect(change.height, "one line each").toBeLessThanOrEqual(48);
    await expectNoSidewaysScroll(page);
  });
});

test.describe("bench tray, keyboard", () => {
  /** Whether a magnet's box lies inside the tray's box, to half a pixel. Null while either is not drawn. */
  async function fitsInTray(tray: Locator, magnet: Locator): Promise<boolean | null> {
    const trayBox = await tray.boundingBox();
    const box = await magnet.boundingBox();
    if (trayBox === null || box === null) return null;
    return box.x >= trayBox.x - 0.5 && box.x + box.width <= trayBox.x + trayBox.width + 0.5;
  }

  test("every bench magnet is fully inside the tray when it takes focus, at 390px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(TEAM);
    await waitForRating(page);
    const tray = page.locator('[data-tray="bench"]');
    const magnets = tray.locator("[data-player]");
    const count = await magnets.count();
    expect(count).toBeGreaterThan(1);
    await magnets.first().focus();
    for (let i = 0; i < count; i++) {
      // The scroll is smooth, so the magnet is checked until it has settled.
      await expect.poll(() => fitsInTray(tray, magnets.nth(i)), { message: `magnet ${i} fits` }).toBe(true);
      await page.keyboard.press("Tab");
    }
  });

  test("with reduced motion the tray moves at once, so the magnet is in view on the first check", async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(TEAM);
    await waitForRating(page);
    const tray = page.locator('[data-tray="bench"]');
    const magnets = tray.locator("[data-player]");
    await magnets.first().focus();
    const last = magnets.last();
    await last.focus();
    expect(await fitsInTray(tray, last)).toBe(true);
  });
});

test.describe("player swap, sample numbers", () => {
  test("opens with nothing chosen and says what to tap first", async ({ page }) => {
    await page.goto(SWAP);
    await expect(page.getByRole("heading", { level: 1, name: /^Swap a player on / })).toBeVisible();
    await expect(page.getByRole("region", { name: "Change in net rating" }).getByText("Tap the player who goes out.")).toBeVisible();
    // The main button waits for someone to go out; the coming-in box opens the picker from the start.
    await expect(buttonNamed(page, "Choose who comes in")).toHaveCount(0);
    await expect(page.getByRole("button", { name: /^Coming in/ })).toBeVisible();
  });

  test("the court and bench are the team board: a tap takes a player out and shows that player in Going out", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    const board = page.getByRole("group", { name: "Team on the board" });
    await expect(board.getByRole("button", { name: /Tap to take out\.$/ }).first()).toBeVisible();
    await board.getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    await expect(page.getByText("Going out")).toBeVisible();
    await expect(buttonNamed(page, "Choose who comes in")).toBeVisible();
  });

  test("a swap: choose who goes out and who comes in, see the change, and keep it", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await page.getByRole("group", { name: "Team on the board" }).getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    await page.getByRole("button", { name: /^Coming in/ }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("option").filter({ hasNotText: "already on this team" }).first().click();
    await expect(page.getByText(/takes the .* minutes of /)).toBeVisible();
    await expect(page.getByText(/^(Better|Worse) by |^No change, likely/).first()).toBeVisible();
    await buttonNamed(page, "Keep this swap").click();
    await expect(page.getByText("is on the team now.")).toBeVisible();
    const swapLink = page.getByRole("link", { name: "open the team in Team builder" });
    await expect(swapLink).toHaveAttribute("href", /^\/\?/);
    await expectSiteLink(page, swapLink);
  });
});

/** The spoken name of a magnet: its label starts with the player's name, then the position. */
async function spokenName(magnet: Locator): Promise<string> {
  const label = await magnet.evaluate((el) => el.querySelector("span")?.textContent ?? "");
  return label.split(", position")[0] ?? "";
}

test.describe("player swap, focus and announcements", () => {
  test("a tap on a player who goes out moves focus to Coming in, and says who goes out", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    const magnet = page.getByRole("group", { name: "Team on the board" }).getByRole("button", { name: /Tap to take out\.$/ }).first();
    const name = await spokenName(magnet);
    await magnet.click();
    await expect(page.getByRole("button", { name: /^Coming in/ })).toBeFocused();
    await expect(page.getByRole("status").filter({ hasText: "goes out." })).toHaveText(`${name} goes out.`);
  });

  test("the first result after the visitor's pick is announced once: Numbers updated.", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await swapOneIn(page);
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "Numbers updated." })).toHaveCount(1);
  });

  test("a good answer after a failure is said once, as Numbers updated", async ({ page }) => {
    await page.addInitScript(RECORD_LIVE);
    await page.goto(`${SWAP}?case=failed`);
    await waitForPanel(page);
    await swapOneIn(page);
    await expect(page.getByText("The numbers could not be worked out.")).toBeVisible();
    await page.getByRole("button", { name: "Retry", exact: true }).click();
    await expect(page.getByText(RESULT).first()).toBeVisible();
    // The shared answer says its update once the new answer has rested for a second.
    await expect.poll(async () => spokenNumbers(page)).toBeGreaterThanOrEqual(1);
    await page.waitForTimeout(1500);
    expect(await spokenLive(page)).toEqual(["Numbers updated"]);
  });

  test("opening a shared link with a result does not announce Numbers updated.", async ({ page }) => {
    await page.goto(SWAP);
    await swapOneIn(page);
    await expect(page.getByText(RESULT).first()).toBeVisible();
    // The address is written a moment after the change: wait until it holds both players.
    await expect.poll(() => new URL(page.url()).searchParams.has("i")).toBe(true);
    await page.goto(page.url());
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "Numbers updated." })).toHaveCount(0);
  });

  test("Keep this swap moves focus to the line that says who is on the team now", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await page.getByRole("group", { name: "Team on the board" }).getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    await page.getByRole("button", { name: /^Coming in/ }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("option").filter({ hasNotText: "already on this team" }).first().click();
    await buttonNamed(page, "Keep this swap").click();
    const status = page.getByRole("status").filter({ hasText: "is on the team now." });
    await expect(status).toBeFocused();
    await expect(status).toHaveText(/^[^.]+ is on the team now\.$/);
  });
});

/** How a button shows that it is on or off. Read in one go: the slow case is over in 600 ms. */
function lookOf(button: Locator): Promise<{ opacity: string; cursor: string }> {
  return button.evaluate((el) => {
    const { opacity, cursor } = getComputedStyle(el);
    return { opacity, cursor };
  });
}
const LOOKS_OFF = { opacity: "0.5", cursor: "not-allowed" };
const LOOKS_ON = { opacity: "1", cursor: "pointer" };

test.describe("player swap, focus while the answer is worked out", () => {
  test("the green button keeps focus after the visitor picks who comes in, while the answer is worked out", async ({ page }) => {
    await page.goto(`${SWAP}?case=slow`);
    await waitForPanel(page);
    await teamBoard(page).getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    await buttonNamed(page, "Choose who comes in").focus();
    await page.keyboard.press("Enter");
    await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" }).nth(0).click();
    const keep = buttonNamed(page, "Keep this swap");
    // The answer takes 600 ms in this case: the button is aria-disabled then, so focus stays on it.
    await expect(keep).toHaveAttribute("aria-disabled", "true");
    expect(await lookOf(keep)).toEqual(LOOKS_OFF);
    await expect(keep).toBeFocused();
    await keep.press("Enter");
    await expect(page.getByText("is on the team now.")).toHaveCount(0);
    await expect(keep).toBeFocused();
    await expect(keep).not.toHaveAttribute("aria-disabled", "true");
    expect(await lookOf(keep)).toEqual(LOOKS_ON);
    await keep.press("Enter");
    await expect(page.getByText("is on the team now.")).toBeVisible();
  });
});

test.describe("team builder, focus after Remove", () => {
  const removes = (page: Page) => page.getByRole("list", { name: "Players on the team" }).getByRole("button", { name: /^Remove / });

  async function openMinutes(page: Page): Promise<void> {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
  }

  test("Remove keeps focus on the Remove of the row that takes its place", async ({ page }) => {
    await openMinutes(page);
    const before = await removes(page).count();
    await removes(page).nth(1).focus();
    await page.keyboard.press("Enter");
    await expect(removes(page)).toHaveCount(before - 1);
    await expect(removes(page).nth(1)).toBeFocused();
  });

  test("Remove of the last player on the team leaves focus on Add player", async ({ page }) => {
    await openMinutes(page);
    let left = await removes(page).count();
    while (left > 1) {
      await removes(page).nth(left - 1).focus();
      await page.keyboard.press("Enter");
      left -= 1;
      await expect(removes(page)).toHaveCount(left);
    }
    await removes(page).first().focus();
    await page.keyboard.press("Enter");
    await expect(buttonNamed(page, "Add player")).toBeFocused();
  });

  test("Remove on the last row keeps focus on the new last row's Remove", async ({ page }) => {
    await openMinutes(page);
    const before = await removes(page).count();
    await removes(page).nth(before - 1).focus();
    await page.keyboard.press("Enter");
    await expect(removes(page)).toHaveCount(before - 1);
    await expect(removes(page).nth(before - 2)).toBeFocused();
  });
});

test.describe("team builder, focus after Add player", () => {
  test("a player added to an empty place of the court leaves focus on the new magnet", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    // The first row is on the floor: taking that player off leaves an empty place there.
    await buttonNamed(page, "Change minutes").click();
    await page.getByRole("button", { name: /^Remove / }).first().click();
    await buttonNamed(page, "Done").click();
    const magnets = teamBoard(page).locator("[data-player]");
    const ids = () => magnets.evaluateAll((all) => all.map((magnet) => magnet.getAttribute("data-player")));
    const before = await ids();
    await teamBoard(page).getByRole("button", { name: /, empty$/ }).first().click();
    await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" }).first().click();
    const focused = teamBoard(page).locator("[data-player]:focus");
    await expect(focused).toHaveCount(1);
    expect(before).not.toContain(await focused.getAttribute("data-player"));
  });

  test("a player added with Add player leaves focus on Add player, so the next one can be added", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    const magnets = teamBoard(page).locator("[data-player]");
    const start = await magnets.count();
    await buttonNamed(page, "Add player").focus();
    for (const added of [1, 2]) {
      await page.keyboard.press("Enter");
      await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" }).first().click();
      await expect(magnets).toHaveCount(start + added);
      await expect(buttonNamed(page, "Add player")).toBeFocused();
    }
  });
});

test.describe("while an answer is worked out, and unrated players", () => {
  test("the players table is dimmed while the new team's answer is worked out, and not after", async ({ page }) => {
    await page.goto(`${TEAM}?case=slow`);
    await waitForRating(page);
    // The table's own wrapper carries the dim class (the class name ends in minutesTable).
    const wrapper = page.locator('[class*="_minutesTable"]');
    await buttonNamed(page, "Change team").click();
    await page.getByRole("listbox", { name: /^Teams of / }).getByRole("option").nth(1).click();
    // The answer takes 600 ms in this case, so the table is dimmed while the next check runs.
    await expect(wrapper).toHaveCSS("opacity", "0.55");
    await waitForRating(page);
    await expect(wrapper).toHaveCSS("opacity", "1");
  });

  test("an unrated player coming in shows a dashed disc, and a rated one a solid disc", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await teamBoard(page).getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    const coming = page.getByRole("button", { name: /^Coming in/ });
    await coming.click();
    const unrated = page.getByRole("dialog").getByRole("option").filter({ hasText: "no rating" }).filter({ hasNotText: "already on this team" }).first();
    // Scrolled first, on its own: the list puts its old scroll back when a press comes in the same frame.
    await unrated.scrollIntoViewIfNeeded();
    await unrated.click();
    // The ring of an empty seat is dashed too, so the player must be in the seat first.
    await expect(coming).not.toContainText("Nobody yet.");
    await expect(coming.locator("xpath=./span[1]")).toHaveCSS("border-top-style", "dashed");
    await coming.click();
    await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "no rating" }).filter({ hasNotText: "already on this team" }).first().click();
    await expect(coming.locator("xpath=./span[1]")).toHaveCSS("border-top-style", "solid");
  });
});

test.describe("minutes slider without a drag end", () => {
  test("changes with no drag end are one undo step, and Undo takes them all back", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const thumb = page.getByRole("slider", { name: /^Minutes for / }).first();
    const before = Number(await thumb.inputValue());
    // Assistive technology moves a slider with input events only, so no drag end comes.
    await thumb.fill(String(before + 2));
    await thumb.fill(String(before + 4));
    await expect(buttonNamed(page, "Undo")).toBeEnabled();
    await buttonNamed(page, "Undo").click();
    await expect(thumb).toHaveValue(String(before));
    await expect(buttonNamed(page, "Undo")).toHaveAttribute("aria-disabled", "true");
  });

  test("arrow keys on one slider in a row are one undo step, closed by leaving the slider", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const thumb = page.getByRole("slider", { name: /^Minutes for / }).first();
    const before = Number(await thumb.inputValue());
    await thumb.focus();
    for (let i = 0; i < 3; i++) await page.keyboard.press("ArrowRight");
    expect(Number(await thumb.inputValue())).toBeGreaterThan(before);
    // Leaving the slider closes the run; one Undo then takes back all three presses.
    await page.keyboard.press("Tab");
    await expect(buttonNamed(page, "Undo")).toBeEnabled();
    await buttonNamed(page, "Undo").click();
    await expect(thumb).toHaveValue(String(before));
    await expect(buttonNamed(page, "Undo")).toHaveAttribute("aria-disabled", "true");
  });
});

test.describe("minutes sliders, one undo step per change", () => {
  const sliders = (page: Page) => page.getByRole("list", { name: "Players on the team" }).getByRole("slider");
  const allMinutes = (page: Page): Promise<number[]> =>
    sliders(page).evaluateAll((inputs) => inputs.map((input) => Number((input as HTMLInputElement).value)));

  async function openMinutes(page: Page): Promise<number[]> {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    return allMinutes(page);
  }

  async function pressKeys(page: Page, key: "ArrowLeft" | "ArrowRight", times: number): Promise<void> {
    for (let i = 0; i < times; i++) await page.keyboard.press(key);
  }

  async function dragBy(page: Page, slider: Locator, x: number): Promise<void> {
    const thumb = await centreOf(thumbOf(slider), "the minutes slider's thumb");
    await mouseDrag(page, thumb, { x: thumb.x + x, y: thumb.y });
  }

  /** Presses Undo once per list, newest first, and checks the minutes are exactly that list each time. */
  async function undoThrough(page: Page, states: readonly number[][]): Promise<void> {
    for (const minutes of states) {
      await expect(buttonNamed(page, "Undo")).not.toHaveAttribute("aria-disabled", "true");
      await buttonNamed(page, "Undo").click();
      await expect.poll(() => allMinutes(page)).toEqual(minutes);
    }
    await expect(buttonNamed(page, "Undo")).toHaveAttribute("aria-disabled", "true");
  }

  test("arrow keys on one slider, then a mouse drag on another, keep both changes as two steps", async ({ page }) => {
    const start = await openMinutes(page);
    await sliders(page).nth(0).focus();
    await pressKeys(page, "ArrowLeft", 40);
    const keyed = await allMinutes(page);
    expect(keyed[0]).toBeCloseTo((start[0] ?? 0) - 4, 5);
    await dragBy(page, sliders(page).nth(1), -160);
    const dragged = await allMinutes(page);
    expect(dragged[1]).toBeLessThan((keyed[1] ?? 0) - 1);
    // Everyone but the dragged player shares the difference, in proportion to the minutes they had.
    const share = (240 - (dragged[1] ?? 0)) / (240 - (keyed[1] ?? 0));
    expect(Math.abs((dragged[0] ?? 0) - (keyed[0] ?? 0) * share)).toBeLessThan(0.15);
    expect(dragged.reduce((sum, m) => sum + m, 0).toFixed(1)).toBe("240.0");
    await undoThrough(page, [keyed, start]);
  });

  test("arrow keys, a mouse drag and arrow keys again on one slider are three steps", async ({ page }) => {
    const start = await openMinutes(page);
    const slider = sliders(page).nth(0);
    await slider.focus();
    await pressKeys(page, "ArrowLeft", 5);
    const keyed = await allMinutes(page);
    await dragBy(page, slider, -160);
    const dragged = await allMinutes(page);
    expect(dragged).not.toEqual(keyed);
    await pressKeys(page, "ArrowRight", 5);
    expect(await allMinutes(page)).not.toEqual(dragged);
    await undoThrough(page, [dragged, keyed, start]);
  });

  test("changes with no drag end on two sliders are two steps, and neither is lost", async ({ page }) => {
    const start = await openMinutes(page);
    // Assistive technology moves a slider with input events only, so no drag end comes.
    await sliders(page).nth(0).fill(String((start[0] ?? 0) - 4));
    const first = await allMinutes(page);
    await sliders(page).nth(1).fill(String((start[1] ?? 0) - 4));
    await undoThrough(page, [first, start]);
  });
});

test.describe("remove on a phone", () => {
  test("Remove has no border or fill, a small label, a 44 pixel target, and stays off the row's line", async ({ page }, testInfo) => {
    test.skip(testInfo.project.name !== "phone", "the phone layout is the one that changes");
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const remove = page.getByRole("button", { name: /^Remove / }).first();
    const row = remove.locator("xpath=ancestor::li[1]");
    const look = await remove.evaluate((el) => {
      const style = getComputedStyle(el);
      return { border: style.borderTopWidth, fill: style.backgroundColor, size: parseFloat(style.fontSize) };
    });
    expect(look.border).toBe("0px");
    expect(look.fill).toMatch(/^rgba\(0, 0, 0, 0\)$|^transparent$/);
    expect(look.size).toBeLessThanOrEqual(14);
    const target = await remove.boundingBox();
    const rowBox = await row.boundingBox();
    if (target === null || rowBox === null) throw new Error("Remove or its row has no box");
    expect(target.height).toBeGreaterThanOrEqual(44);
    expect(target.width).toBeGreaterThanOrEqual(44);
    // The row's own line is its bottom edge; the target must end above it.
    expect(target.y + target.height).toBeLessThan(rowBox.y + rowBox.height - 1);
    expect(target.y).toBeGreaterThanOrEqual(rowBox.y);
  });
});

test.describe("the dropped-link note", () => {
  for (const [page, route, next] of [
    ["team builder", TEAM, "Projected rating"],
    ["player swap", SWAP, "Change in net rating"],
  ] as const) {
    test(`on the ${page} page, the results start a section gap below the note`, async ({ page: browser }) => {
      await browser.goto(`${route}?t=99999`);
      const note = browser.getByRole("region", { name: "Left out of the shared link", exact: true });
      await expect(note).toBeVisible();
      const noteBox = await note.boundingBox();
      const nextBox = await browser.getByRole("region", { name: next, exact: true }).boundingBox();
      if (noteBox === null || nextBox === null) throw new Error("the note or the results have no box");
      expect(nextBox.y - (noteBox.y + noteBox.height)).toBeGreaterThanOrEqual(24);
    });
  }
});

test.describe("bench tray, pointer", () => {
  test("a press on a bench magnet that sticks out does not move the tray", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(TEAM);
    await waitForRating(page);
    const tray = page.locator('[data-tray="bench"]');
    const magnets = tray.locator("[data-player]");
    const trayBox = await tray.boundingBox();
    if (trayBox === null) throw new Error("the bench tray has no box");
    const trayRight = trayBox.x + trayBox.width;
    let target: Locator | null = null;
    for (let i = 0; i < (await magnets.count()); i++) {
      const box = await magnets.nth(i).boundingBox();
      // A magnet cut by the tray's right edge, with its left edge still in view to press.
      if (box !== null && box.x + box.width > trayRight && box.x < trayRight - 8) {
        target = magnets.nth(i);
        break;
      }
    }
    if (target === null) throw new Error("no bench magnet sticks out at 390px, so the press cannot be checked");
    const box = await target.boundingBox();
    if (box === null) throw new Error("the magnet has no box");
    const before = await tray.evaluate((el) => el.scrollLeft);
    await page.mouse.click(box.x + 6, box.y + box.height / 2);
    await expect.poll(() => tray.evaluate((el) => el.scrollLeft)).toBe(before);
  });
});

test.describe("copy refused on a narrow screen", () => {
  test("at 320px the copy-refused sentence wraps inside the screen", async ({ page }) => {
    // Installed Chrome allows the copy and the headless shell refuses it, so the refusal is set here.
    await page.addInitScript(() => {
      Object.defineProperty(navigator, "clipboard", {
        value: { writeText: () => Promise.reject(new Error("refused")) },
        configurable: true,
      });
    });
    await page.setViewportSize({ width: 320, height: 800 });
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Copy link").click();
    const sentence = page.getByRole("status").filter({ hasText: "Copy the address from your browser" });
    await expect(sentence).toBeVisible();
    const box = await sentence.boundingBox();
    if (box === null) throw new Error("the sentence has no box");
    // One line of this text is about 18 pixels; two or more lines are well past 30.
    expect(box.height).toBeGreaterThan(30);
    expect(box.x + box.width).toBeLessThanOrEqual(320);
  });
});

test.describe("team builder, engine failed", () => {
  test("a failed answer says so, Retry asks again, and the result comes", async ({ page }) => {
    await page.goto(`${TEAM}?case=failed`);
    const retry = buttonNamed(page, "Retry");
    await expect(retry).toBeVisible();
    await retry.click();
    await waitForRating(page);
    await expect(retry).toHaveCount(0);
  });
});

test.describe("waitForChange waits for a new answer", () => {
  test("a click that asks nothing makes waitForChange fail, and a click that asks makes it pass", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    const heading = page.getByRole("heading", { level: 1 });
    await expect(waitForChange(page, () => heading.click(), 1500)).rejects.toThrow();
    await waitForChange(page, () => page.getByRole("group", { name: "Team on the board" }).getByRole("button", { name: /Tap to take out\.$/ }).first().click());
    await expect(page.getByText("Going out")).toBeVisible();
  });
});

test.describe("test page cases, both pages", () => {
  const LONG_NAME = "Giannis Antetokounmpo";
  const PROBLEM =
    "A team needs five players with minutes. This one has 3, so give another player minutes or add one.";

  for (const size of [20, 33]) {
    test(`team builder ?case=roster${size} lists ${size} players, one of them long-named`, async ({ page }) => {
      await page.goto(`${TEAM}?case=roster${size}`);
      await waitForRating(page);
      await buttonNamed(page, "Change minutes").click();
      const list = page.getByRole("list", { name: "Players on the team" });
      await expect(list.getByRole("listitem")).toHaveCount(size);
      await expect(list.getByText(LONG_NAME).first()).toBeVisible();
    });

    test(`player swap ?case=roster${size} puts ${size} players on the board`, async ({ page }) => {
      await page.goto(`${SWAP}?case=roster${size}`);
      await waitForPanel(page);
      await expect(page.getByRole("group", { name: "Team on the board" }).locator("[data-player]")).toHaveCount(size);
    });
  }

  test("team builder ?case=problem names the problem in words", async ({ page }) => {
    await page.goto(`${TEAM}?case=problem`);
    await expect(page.getByText(PROBLEM)).toBeVisible();
  });

  test("team builder ?case=problem shows no play links, since the team is not full and valid", async ({ page }) => {
    await page.goto(`${TEAM}?case=problem`);
    await expect(page.getByText(PROBLEM)).toBeVisible();
    await expect(page.getByRole("link", { name: /^Play (this team in the Simulator|a season with this team)/ })).toHaveCount(0);
  });

  test("player swap ?case=problem names the problem in words", async ({ page }) => {
    await page.goto(`${SWAP}?case=problem`);
    await swapOneIn(page);
    await expect(page.getByText(PROBLEM)).toBeVisible();
  });

  test("player swap ?case=problem: Keep this swap is off and looks off", async ({ page }) => {
    await page.goto(`${SWAP}?case=problem`);
    await swapOneIn(page);
    await expect(page.getByText(PROBLEM)).toBeVisible();
    const keep = buttonNamed(page, "Keep this swap");
    await expect(keep).toHaveAttribute("aria-disabled", "true");
    expect(await lookOf(keep)).toEqual(LOOKS_OFF);
  });

  test("player swap ?case=failed: Retry asks again, and the change comes", async ({ page }) => {
    await page.goto(`${SWAP}?case=failed`);
    await swapOneIn(page);
    const retry = buttonNamed(page, "Retry");
    await expect(retry).toBeVisible();
    await retry.click();
    await expect(page.getByText(/^(Better|Worse) by |^No change, likely/).first()).toBeVisible();
  });
});

test.describe("states, both pages", () => {
  test("team builder ?case=loading says it is loading the files, then shows the result", async ({ page }) => {
    await page.goto(`${TEAM}?case=loading`);
    await expect(page.getByText("Loading the data").first()).toBeVisible();
    await waitForRating(page);
  });

  test("player swap ?case=loading says it is loading the files, then shows the board", async ({ page }) => {
    await page.goto(`${SWAP}?case=loading`);
    await expect(page.getByText("Loading the data").first()).toBeVisible();
    await expect(page.getByRole("group", { name: "Team on the board" })).toBeVisible();
  });

  test("team builder ?case=firstFails: Retry loads the files and the result comes", async ({ page }) => {
    await page.goto(`${TEAM}?case=firstFails`);
    const retry = buttonNamed(page, "Retry");
    await expect(retry).toBeVisible();
    await retry.click();
    await waitForRating(page);
  });

  test("player swap ?case=firstFails: Retry loads the files and the board comes", async ({ page }) => {
    await page.goto(`${SWAP}?case=firstFails`);
    const retry = buttonNamed(page, "Retry");
    await expect(retry).toBeVisible();
    await retry.click();
    await expect(page.getByRole("group", { name: "Team on the board" })).toBeVisible();
  });

  test("team builder ?case=failed says the players table has no numbers yet, next to Retry", async ({ page }) => {
    await page.goto(`${TEAM}?case=failed`);
    await expect(buttonNamed(page, "Retry")).toBeVisible();
    await expect(page.getByText("No numbers yet").first()).toBeVisible();
  });

  test("player swap, real route: a swap shows its change from the served files", async ({ page }) => {
    await useFixtureData(page);
    await page.goto("/swap/");
    await swapOneIn(page);
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await expect(page.getByText(/not connected/i)).toHaveCount(0);
  });

  test("team builder, real route: the players table shows numbers, not a not-connected note", async ({ page }) => {
    await useFixtureData(page);
    await page.goto("/");
    await expect(page.getByText("No numbers yet")).toHaveCount(0);
    await expect(page.getByText(/not connected/i)).toHaveCount(0);
  });
});

/** The ids on a fixture team's roster, in the file's order. */
function rosterIds(teamId: number): number[] {
  return (teamsFile.teams.find((t) => t.id === teamId)?.roster ?? []).map((slot) => slot.playerId);
}

test.describe("links, both pages", () => {
  test("team builder: a link to a 33 player team opens those 33", async ({ page }) => {
    await page.goto(`${TEAM}?case=roster33`);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    await page.getByRole("list", { name: "Players on the team" }).getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(() => new URL(page.url()).searchParams.has("s")).toBe(true);
    // The same case keeps the sample's 33 players in the data, as the real team's would be.
    const link = new URL(page.url());
    link.searchParams.set("case", "roster33");
    await page.goto(`${link.pathname}${link.search}`);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    await expect(page.getByRole("list", { name: "Players on the team" }).getByRole("listitem")).toHaveCount(33);
  });

  test("team builder: a broken link opens the team it can and says what it left out", async ({ page }) => {
    await page.goto(`${TEAM}?t=99999`);
    await expect(page.getByRole("region", { name: "Left out of the shared link", exact: true })).toBeVisible();
    await waitForRating(page);
  });

  test("player swap: a stranger going out is left out and named, and nothing is drawn as going out", async ({ page }) => {
    const stranger = rosterIds(2).find((id) => !rosterIds(1).includes(id)) ?? -1;
    await page.goto(`${SWAP}?t=1&o=${stranger}`);
    const city = teamsFile.teams.find((t) => t.id === 1)?.city ?? "";
    await expect(page.getByRole("region", { name: "Left out of the shared link", exact: true })).toContainText(
      `is not on the ${city} team, so that part of the link was left out.`,
    );
    await expect(page.getByRole("region", { name: "Change in net rating" })).toContainText("Tap the player who goes out.");
  });

  test("player swap: a link whose incoming player is already on the team says so and leaves them out", async ({ page }) => {
    await page.goto(SWAP);
    await swapOneIn(page);
    await expect.poll(() => new URL(page.url()).searchParams.has("o")).toBe(true);
    const link = new URL(page.url());
    const out = link.searchParams.get("o");
    // Someone on the team who is not the one going out: the first slot is the one going out, so skip it.
    const onTeam = (link.searchParams.get("s") ?? "").split(",").map((slot) => slot.split(":")[0]).find((id) => id !== out) ?? "";
    link.searchParams.set("i", onTeam);
    await page.goto(`${SWAP}${link.search}`);
    const note = page.getByRole("region", { name: "Left out of the shared link", exact: true });
    await expect(note).toContainText("already on the team");
    // A player is named, never a pronoun: the page's rule for every note (see the plan's Words section).
    await expect(note).not.toContainText(/\b(he|him|his|himself)\b/);
  });
});

test.describe("menu and Back, both pages", () => {
  test("team builder: a change, then another tool from the menu, then Back: the same team, minutes and numbers", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    await page.getByRole("list", { name: "Players on the team" }).getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    const list = page.getByRole("list", { name: "Players on the team" });
    await expect(list).toBeVisible();
    const minutes = async (): Promise<string[]> => (await list.locator("output").allTextContents()).sort();
    const minutesBefore = await minutes();
    const title = await page.getByRole("heading", { level: 1 }).textContent();
    // The change is still inside the 150 ms link delay: the menu must not drop it.
    await page.getByRole("navigation", { name: "Tools" }).getByRole("link", { name: "Player swap" }).click();
    await expect(page).toHaveURL(/\/swap\/$/);
    await page.goBack();
    await waitForRating(page);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(title ?? "");
    await buttonNamed(page, "Change minutes").click();
    await expect.poll(minutes).toEqual(minutesBefore);
  });

  test("player swap: a swap, then another tool from the menu, then Back: the same numbers", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await swapOneIn(page);
    const panel = page.getByRole("region", { name: "Change in net rating" });
    await expect(page.getByText(/^(Better|Worse) by |^No change, likely/).first()).toBeVisible();
    const before = await panel.textContent();
    await page.getByRole("navigation", { name: "Tools" }).getByRole("link", { name: "Team builder" }).click();
    await expect(page).toHaveURL(/\/$/);
    await page.goBack();
    await expect(page.getByText(/^(Better|Worse) by |^No change, likely/).first()).toBeVisible();
    await expect.poll(() => panel.textContent()).toBe(before);
  });

  test("team builder: Back, then Forward, goes to the player swap", async ({ page }) => {
    // The menu goes to the real routes, so the fixture files serve them.
    await useFixtureData(page);
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const list = page.getByRole("list", { name: "Players on the team" });
    await list.getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    await expect(buttonNamed(page, "Undo")).toBeEnabled();
    await page.getByRole("navigation", { name: "Tools" }).getByRole("link", { name: "Player swap" }).click();
    await expect(page).toHaveURL(/\/swap\/$/);
    await page.goBack();
    await waitForRating(page);
    await page.goForward();
    await expect(page).toHaveURL(/\/swap\/$/);
    await expect(page.getByRole("region", { name: "Change in net rating" })).toContainText("Tap the player who goes out.");
  });

  test("player swap: Back, then Forward, goes to the team builder", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await swapOneIn(page);
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await page.getByRole("navigation", { name: "Tools" }).getByRole("link", { name: "Team builder" }).click();
    await expect(page).toHaveURL(/\/$/);
    await page.goBack();
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await page.goForward();
    await expect(page).toHaveURL(/\/$/);
  });
});

/** A magnet's button, found by the name it starts with (the board's magnets say where they are after the comma). */
function magnetNamed(scope: Locator, name: string): Locator {
  return scope.getByRole("button", { name: new RegExp(`^${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")},`) });
}

/** The team board's group, the court and bench as the page names them. */
function teamBoard(page: Page): Locator {
  return page.getByRole("group", { name: "Team on the board" });
}

/** Presses the mouse at one point, moves it to another in steps, and lets go. */
async function mouseDrag(page: Page, from: { x: number; y: number }, to: { x: number; y: number }): Promise<void> {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + 3, from.y);
  await page.mouse.move(to.x, to.y, { steps: 14 });
  await page.mouse.up();
}

/** The centre of a box that is drawn, or a failure that names what has no box. */
/**
 * The slider's thumb, the element a mouse presses. Its hidden input is inside it, and a press on the
 * input's own box is not a press on the thumb.
 */
function thumbOf(slider: Locator): Locator {
  return slider.locator("xpath=ancestor::*[contains(@class,'thumb')][1]");
}

async function centreOf(locator: Locator, what: string): Promise<{ x: number; y: number }> {
  const box = await locator.boundingBox();
  if (box === null) throw new Error(`${what} has no box`);
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

test.describe("team builder, actions", () => {
  test("change team: the old numbers never sit under the new team's name", async ({ page }) => {
    await page.goto(`${TEAM}?case=slow`);
    await waitForRating(page);
    const title = page.getByRole("heading", { level: 1 });
    const hero = page.getByRole("region", { name: "Projected rating" });
    const oldTitle = await title.textContent();
    const oldHero = await hero.textContent();
    const impacts = () => page.getByRole("table", { name: "Players, most minutes first" }).locator("tbody td:last-child").allTextContents();
    const oldImpacts = await impacts();
    await buttonNamed(page, "Change team").click();
    await page.getByRole("listbox", { name: /^Teams of / }).getByRole("option").nth(1).click();
    await expect(title).not.toHaveText(oldTitle ?? "");
    // The old rating's label and its impacts are gone at once, while the new team's answer is worked out.
    const label = page.getByText("Projected net rating, points per 100 possessions");
    await expect(label).toHaveCount(0, { timeout: 400 });
    expect(await impacts()).not.toEqual(oldImpacts);
    await expect(label).toBeVisible();
    // The answer for the new team takes 600 ms in this case, so the old figures must be gone by now.
    // Only the figures are compared: the hero also names the team, so its text always changes.
    expect(numbersIn(await hero.textContent())).not.toEqual(numbersIn(oldHero));
    // Once the new team's answer is in, its figures are its own, not the old team's under a new name.
    await waitForRating(page);
    expect(numbersIn(await hero.textContent())).not.toEqual(numbersIn(oldHero));
  });

  test("add a player, then remove one, on a 20 player team", async ({ page }) => {
    await page.goto(`${TEAM}?case=roster20`);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const rows = page.getByRole("list", { name: "Players on the team" }).getByRole("listitem");
    await expect(rows).toHaveCount(20);
    await buttonNamed(page, "Add player").click();
    await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" }).first().click();
    await expect(rows).toHaveCount(21);
    await page.getByRole("button", { name: /^Remove / }).last().click();
    await expect(rows).toHaveCount(20);
  });

  test("a bench player dragged with the mouse to the floor trades places, and the bench lists the one who came off", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    const bench = page.locator('[data-tray="bench"]');
    const floorMagnet = teamBoard(page).locator("[data-player]").first();
    const floorName = await spokenName(floorMagnet);
    const benchMagnet = bench.locator("[data-player]").first();
    const benchName = await spokenName(benchMagnet);
    await mouseDrag(page, await centreOf(benchMagnet, "the bench magnet"), await centreOf(floorMagnet, "the floor magnet"));
    await expect(magnetNamed(bench, floorName)).toHaveCount(1);
    await expect(magnetNamed(bench, benchName)).toHaveCount(0);
  });

  test("a mouse drag of a court player to the bench moves that player onto the bench", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    const bench = page.locator('[data-tray="bench"]');
    const courtMagnet = teamBoard(page).locator("[data-player]").first();
    const name = await spokenName(courtMagnet);
    await mouseDrag(page, await centreOf(courtMagnet, "the court magnet"), await centreOf(bench, "the bench"));
    await expect(magnetNamed(bench, name)).toHaveCount(1);
  });

  test("a minutes drag of 10 or more ticks shows the number and the changes, and one Undo brings all back", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const slider = page.getByRole("slider", { name: /^Minutes for / }).first();
    const step = Number(await slider.getAttribute("step"));
    const before = Number(await slider.inputValue());
    await expect(thumbOf(slider)).toHaveClass(/thumb/);
    const thumb = await centreOf(thumbOf(slider), "the minutes slider's thumb");
    await mouseDrag(page, thumb, { x: thumb.x + 200, y: thumb.y });
    expect(Number(await slider.inputValue()) - before).toBeGreaterThanOrEqual(10 * step);
    await expect(page.getByText("Everyone else shares the difference, so the team stays at 240.")).toBeVisible();
    await buttonNamed(page, "Undo").click();
    await expect(slider).toHaveValue(String(before));
    await expect(buttonNamed(page, "Undo")).toHaveAttribute("aria-disabled", "true");
  });

  test("Reset team brings the real roster back and is off again", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    const list = page.getByRole("list", { name: "Players on the team" });
    const minutes = async (): Promise<string[]> => (await list.locator("output").allTextContents()).sort();
    const real = await minutes();
    await list.getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(minutes).not.toEqual(real);
    await buttonNamed(page, "Reset team").click();
    await expect.poll(minutes).toEqual(real);
    await expect(buttonNamed(page, "Reset team")).toBeDisabled();
  });

  test("Undo keeps focus on Undo, so the keyboard user can press it again", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    await page.getByRole("list", { name: "Players on the team" }).getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    await buttonNamed(page, "Undo").focus();
    await page.keyboard.press("Enter");
    await expect(buttonNamed(page, "Undo")).toBeFocused();
  });

  test("Change minutes opens the minutes and Done closes them", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change minutes").click();
    await expect(page.getByRole("list", { name: "Players on the team" })).toBeVisible();
    await buttonNamed(page, "Done").click();
    await expect(page.getByRole("list", { name: "Players on the team" })).toHaveCount(0);
    await expect(buttonNamed(page, "Change minutes")).toBeVisible();
  });
});

test.describe("player swap, actions", () => {

  test("a player on the floor and a player on the bench can each go out", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    const board = teamBoard(page);
    const floorName = await spokenName(board.getByRole("button", { name: /Tap to take out\.$/ }).first());
    await board.getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    await expect(page.getByRole("status").filter({ hasText: "goes out." })).toHaveText(`${floorName} goes out.`);
    await page.goto(SWAP);
    await waitForPanel(page);
    const benchMagnet = page.locator('[data-tray="bench"]').getByRole("button", { name: /Tap to take out\.$/ }).first();
    const benchName = await spokenName(benchMagnet);
    await benchMagnet.click();
    await expect(page.getByRole("status").filter({ hasText: "goes out." })).toHaveText(`${benchName} goes out.`);
  });

  test("another player coming in shows no old result while the new one is worked out", async ({ page }) => {
    await page.goto(`${SWAP}?case=slow`);
    await waitForPanel(page);
    await teamBoard(page).getByRole("button", { name: /Tap to take out\.$/ }).first().click();
    await page.getByRole("button", { name: /^Coming in/ }).click();
    const incoming = page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" });
    await incoming.nth(0).click();
    const headline = page.getByText(RESULT).first();
    await expect(headline).toBeVisible();
    const oldHeadline = await headline.textContent();
    await page.getByRole("button", { name: /^Coming in/ }).click();
    await page.getByRole("dialog").getByRole("option").filter({ hasNotText: "already on this team" }).nth(1).click();
    // The answer takes 600 ms in this case, so the old result must already be gone from the screen.
    const shown = (await headline.count()) === 0 ? null : await headline.textContent();
    expect(shown).not.toBe(oldHeadline);
    await expect(headline).toBeVisible();
  });

  test("Keep this swap puts the incoming player on the team", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await swapOneIn(page);
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await buttonNamed(page, "Keep this swap").click();
    await expect(page.getByText("is on the team now.")).toBeVisible();
    const said = (await page.getByText("is on the team now.").textContent()) ?? "";
    const name = said.replace(" is on the team now.", "");
    await expect(magnetNamed(teamBoard(page), name)).toHaveCount(1);
  });

  test("open the team in Team builder goes to the team builder with the swap's team", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await swapOneIn(page);
    await expect(page.getByText(RESULT).first()).toBeVisible();
    await buttonNamed(page, "Keep this swap").click();
    await expect(page.getByText("is on the team now.")).toBeVisible();
    await expect.poll(() => new URL(page.url()).searchParams.has("t")).toBe(true);
    const team = new URL(page.url()).searchParams.get("t");
    await page.getByRole("link", { name: "open the team in Team builder" }).click();
    // The team builder's address is "/" with the same team in t=. The sample page's own address also has t=, so the path is checked.
    await expect.poll(() => new URL(page.url()).pathname).toBe("/");
    expect(new URL(page.url()).searchParams.get("t")).toBe(team);
  });
});

/** Both tool pages with their route, and how each one says it has loaded. */
const LAYOUT_PAGES = [
  { name: "team builder", route: TEAM, ready: waitForRating },
  { name: "player swap", route: SWAP, ready: waitForPanel },
] as const;

test.describe("layout, both pages", () => {
  for (const { name, route, ready } of LAYOUT_PAGES) {
    for (const query of ["", "?case=roster33"]) {
      test(`${name}${query}: no sideways scroll at 320, 768, 1024 and 1920px`, async ({ page }) => {
        for (const width of [320, 768, 1024, 1920]) {
          await page.setViewportSize({ width, height: 900 });
          await page.goto(`${route}${query}`);
          await ready(page);
          await expectNoSidewaysScroll(page);
        }
      });
    }

    for (const scheme of ["light", "dark"] as const) {
      for (const width of [390, 1360]) {
        test(`${name}: no axe violations, ${scheme} at ${width}px`, async ({ page }) => {
          await page.setViewportSize({ width, height: 900 });
          await page.emulateMedia({ colorScheme: scheme });
          await page.goto(route);
          await ready(page);
          const results = await new AxeBuilder({ page }).analyze();
          expect(results.violations).toEqual([]);
        });
      }
    }

    test(`${name}: every button is 44 pixels high on the phone project, 40 elsewhere`, async ({ page }, testInfo) => {
      await page.setViewportSize({ width: 390, height: 900 });
      await page.goto(route);
      await ready(page);
      const heights = await page.getByRole("button").evaluateAll((buttons) => buttons.map((b) => b.getBoundingClientRect().height));
      const minimum = testInfo.project.name === "phone" ? 44 : 40;
      expect(heights.length, "the page has buttons").toBeGreaterThan(0);
      for (const height of heights) expect(height).toBeGreaterThanOrEqual(minimum);
    });

    test(`${name}: the head's last button ends at the head's right edge, at 390 and 1360px`, async ({ page }) => {
      for (const width of [390, 1360]) {
        await page.setViewportSize({ width, height: 900 });
        await page.goto(route);
        await ready(page);
        const head = page.locator("header").filter({ has: buttonNamed(page, "Change team") });
        const edges = await head.first().evaluate((head) => {
          const padding = parseFloat(getComputedStyle(head).paddingRight);
          const buttons = [...head.querySelectorAll("button")].map((b) => b.getBoundingClientRect().right);
          return { inner: head.getBoundingClientRect().right - padding, last: Math.max(...buttons), count: buttons.length };
        });
        expect(edges.count, "the head has buttons").toBeGreaterThan(0);
        expect(Math.abs(edges.last - edges.inner), `the last button at ${width}px`).toBeLessThanOrEqual(1);
      }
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

test.describe("last wording, team pages", () => {
  test("the team builder says how good the group should be, the range, and from which season the rating runs", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    // The fixture's rosters are the season in progress, so the note names the day they were read (its asOf).
    await expect(page.getByText(`Rosters of 20 October 2025, minutes so far this season.`)).toBeVisible();
    await expect(page.getByText(RANGE_SENTENCE)).toBeVisible();
    await expect(page.getByText(RATING_FROM).first()).toBeVisible();
  });

  test("the player swap says how good the group should be, the range, and from which season the rating runs", async ({ page }) => {
    await page.goto(SWAP);
    await waitForPanel(page);
    await swapOneIn(page);
    await expect(page.getByText(`How good this group should be from here, not how it did in ${teamsFile.season}.`)).toBeVisible();
    await expect(page.getByText(RANGE_SENTENCE)).toBeVisible();
    await expect(page.getByText(RATING_FROM).first()).toBeVisible();
  });
});

test.describe("team builder, a team of any year", () => {
  const TEAM_LIST = (season: string) => new RegExp(`^Teams of ${season}$`);

  test("opens the picker on the current season, with its teams and a visible Season label", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByLabel("Season")).toHaveValue("2025-26");
    await expect(dialog.getByRole("listbox", { name: TEAM_LIST("2025-26") })).toBeVisible();
  });

  test("keeps focus on the season select when the season changes, and lists that season's teams", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    const season = dialog.getByLabel("Season");
    await expect(season).toBeFocused();
    await season.selectOption("2012-13");
    await expect(season).toBeFocused();
    await expect(dialog.getByRole("listbox", { name: TEAM_LIST("2012-13") })).toBeVisible();
  });

  test("a season file that fails shows Retry, the team on the page stays, and Retry lists the teams", async ({ page }) => {
    await page.goto(`${TEAM}?case=seasonFails`);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Season").selectOption("2012-13");
    await expect(dialog.getByText("The teams did not load")).toBeVisible();
    await dialog.getByRole("button", { name: "Retry", exact: true }).click();
    await expect(dialog.getByRole("listbox", { name: TEAM_LIST("2012-13") })).toBeVisible();
    await dialog.getByRole("button", { name: "Close", exact: true }).click();
    await expect(titleHeading(page)).toBeVisible();
  });

  test("a late answer for a season left behind is ignored", async ({ page }) => {
    await page.goto(`${TEAM}?case=seasonLate`);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    const season = dialog.getByLabel("Season");
    await season.selectOption("2012-13");
    await season.selectOption("2025-26");
    await expect(dialog.getByRole("listbox", { name: TEAM_LIST("2025-26") })).toBeVisible();
    // The 2012-13 file arrives after 1.2 s; the list must still be 2025-26's.
    await page.waitForTimeout(1500);
    await expect(dialog.getByRole("listbox", { name: TEAM_LIST("2025-26") })).toBeVisible();
    await expect(season).toHaveValue("2025-26");
  });

  test("picking a team of an older season puts its roster on the board and names that year", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("listbox", { name: TEAM_LIST("2012-13") }).getByRole("option").first().click();
    await expect(page.getByRole("heading", { level: 1, name: /, 2012-13$/ })).toBeVisible();
    await expect(page.getByText(/^How good this group should be/)).toBeVisible();
  });

  test("the picker has no sideways scroll at 390 and 1360 px, and no accessibility violations", async ({ page }) => {
    for (const width of [390, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(TEAM);
      await waitForRating(page);
      await buttonNamed(page, "Change team").click();
      await expect(page.getByRole("dialog").getByLabel("Season")).toBeVisible();
      await expectNoSidewaysScroll(page);
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations).toEqual([]);
      await page.keyboard.press("Escape");
    }
  });
});

test.describe("team builder, two editors on one page", () => {
  const PAIR = "/parts/team/pair/";

  test("two editors keep their own boards and history, and their ids do not repeat", async ({ page }) => {
    await page.goto(PAIR);
    const home = page.getByRole("region", { name: "Home team", exact: true });
    const away = page.getByRole("region", { name: "Away team", exact: true });
    await expect(home).toBeVisible();
    await expect(away).toBeVisible();
    // The page puts each editor's Change team button before its editor.
    await page.getByRole("button", { name: "Change team", exact: true }).first().click();
    await page.getByRole("dialog").getByRole("listbox").getByRole("option").nth(2).click();
    await expect(home.getByRole("button", { name: "Undo", exact: true })).toBeEnabled();
    await expect(away.getByRole("button", { name: "Undo", exact: true })).toHaveAttribute("aria-disabled", "true");
    const repeated = await page.evaluate(() => {
      const ids = [...document.querySelectorAll("[id]")].map((el) => el.id);
      return ids.filter((id, index) => ids.indexOf(id) !== index);
    });
    expect(repeated).toEqual([]);
  });

  test("two editors have no sideways scroll at 390 and 1360 px", async ({ page }) => {
    for (const width of [390, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAIR);
      await expect(page.getByRole("region", { name: "Away team", exact: true })).toBeVisible();
      await expectNoSidewaysScroll(page);
    }
  });
});

test.describe("range text fits its table", () => {
  /** Every range table's words are inside its box: no scroll inside the box, and no text past its right edge. */
  async function rangeTextProblems(page: Page): Promise<string[]> {
    return page.evaluate(() => {
      const problems: string[] = [];
      for (const table of document.querySelectorAll("table")) {
        const box = table.parentElement;
        if (box === null) continue;
        if (box.scrollWidth > box.clientWidth) problems.push(`inner scroll ${box.scrollWidth} > ${box.clientWidth}`);
        const edge = box.getBoundingClientRect().right;
        for (const el of table.querySelectorAll<HTMLElement>("th, td, span")) {
          const text = el.textContent?.trim() ?? "";
          if (text !== "" && el.children.length === 0 && el.getBoundingClientRect().right > edge + 0.5) {
            problems.push(text);
          }
        }
        // From a 500px box the range track keeps 80px, so a 3-point range is wider than its dot.
        const track = table.querySelector<HTMLElement>("[data-role=ends]")?.previousElementSibling as HTMLElement | null;
        if (track && box.clientWidth >= 500 && track.getBoundingClientRect().width > 0) {
          const trackWidth = track.getBoundingClientRect().width;
          if (trackWidth < 80) problems.push(`track ${Math.round(trackWidth)}px in a ${box.clientWidth}px box`);
        }
      }
      return problems;
    });
  }

  /** Sets every range table's box to `width` px, the way a narrow column would hold it, and checks the box is that wide. */
  async function setBoxWidth(page: Page, width: number): Promise<void> {
    const widths = await page.evaluate((w) => {
      return [...document.querySelectorAll("table")].map((table) => {
        const box = table.parentElement;
        const holder = box?.parentElement;
        if (box === null || holder === null || holder === undefined) return -1;
        holder.style.width = `${w}px`;
        return box.clientWidth;
      });
    }, width);
    for (const measured of widths) expect(measured, `a box of ${width}px`).toBe(width);
  }

  // 320 and 390 are phones; 995 and 996 are the stacking point (each editor 450px at 996, stacked at 995).
  for (const width of [320, 390, 995, 996, 1100, 1360]) {
    test(`the pair page's range text is not clipped and has no sideways scroll at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto("/parts/team/pair/");
      await expect(page.getByRole("region", { name: "Away team", exact: true })).toBeVisible();
      expect(await rangeTextProblems(page)).toEqual([]);
      await expectNoSidewaysScroll(page);
    });
  }

  test("two editors stack below 450px each and sit side by side from 450px each", async ({ page }) => {
    await page.goto("/parts/team/pair/");
    for (const [width, sideBySide] of [[995, false], [996, true]] as const) {
      await page.setViewportSize({ width, height: 900 });
      const home = await page.getByRole("region", { name: "Home team", exact: true }).boundingBox();
      const away = await page.getByRole("region", { name: "Away team", exact: true }).boundingBox();
      expect(home && away, `boxes at ${width}px`).toBeTruthy();
      if (!home || !away) continue;
      expect(Math.abs(home.y - away.y) < 2, `side by side at ${width}px`).toBe(sideBySide);
      if (sideBySide) {
        expect(home.width, `home width at ${width}px`).toBeGreaterThanOrEqual(450);
        expect(away.width, `away width at ${width}px`).toBeGreaterThanOrEqual(450);
      }
    }
  });

  test("range text fits at container widths 450, 520, 630 and 1296px, with the longest name and the widest range", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto("/parts/ui/");
    await expect(page.getByRole("table", { name: "A long name and a double position" })).toBeVisible();
    // The page's longest name is already in one table; the widest range is written into every range end.
    await page.evaluate(() => {
      for (const span of document.querySelectorAll("span")) {
        if (span.children.length === 0 && / to /.test(span.textContent ?? "")) span.textContent = "\u221210.4 to +10.4";
      }
    });
    for (const width of [450, 520, 630, 1296]) {
      await setBoxWidth(page, width);
      expect(await rangeTextProblems(page), `at ${width}px`).toEqual([]);
    }
  });
});

test.describe("team builder, the address, the words and the editors", () => {
  const PAIR = "/parts/team/pair/";
  /** The player both pair editors can hold: Quincy Aldous is on Halvard's roster, not Bayport's. */
  const ALDOUS = 133;
  /** Picks a player in the open player picker, by searching for his name. */
  async function pickPlayer(page: Page, name: string): Promise<void> {
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("searchbox").fill(name);
    await dialog.getByRole("option", { name: new RegExp(name) }).click();
  }

  test("the address keeps 2012-13 after a pick, an edit, Reset and Undo", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Kestrels/ }).click();
    await expect(page.getByRole("heading", { level: 1, name: /, 2012-13$/ })).toBeVisible();
    await expect(page).toHaveURL(/y=2012-13/);
    await buttonNamed(page, "Add player").click();
    await pickPlayer(page, "Keanu Abara");
    await expect(page.getByText("Keanu Abara joins the bench", { exact: false }).first()).toBeVisible();
    await expect(page).toHaveURL(/y=2012-13/);
    await buttonNamed(page, "Reset team").click();
    await expect(page).toHaveURL(/y=2012-13/);
    await buttonNamed(page, "Undo").click();
    await expect(page).toHaveURL(/y=2012-13/);
  });

  test("a player added to a 2012-13 team has the minutes that team gave him that season", async ({ page }) => {
    // Keanu Abara had 32.73 minutes in 2012-13 and 33.2 in the 2025-26 file: the season's figure is the one.
    await page.goto(`${TEAM}?t=1&y=2012-13`);
    await waitForRating(page);
    await buttonNamed(page, "Add player").click();
    await pickPlayer(page, "Keanu Abara");
    await expect(page.getByText("Keanu Abara joins the bench with 32.7 minutes.", { exact: true }).first()).toBeVisible();
  });

  test("a link to a team that did not play that year opens the first visit's team and says so", async ({ page }) => {
    await page.goto(`${TEAM}?case=missingTeam&t=2&y=2012-13`);
    await expect(page.getByText(/^Bayport Lanterns did not play in 2012-13, so Halvard Tides is shown instead\.$/)).toBeVisible();
    await expect(page.getByText(/undefined|null|Error/)).toHaveCount(0);
    await expect(titleHeading(page)).toBeVisible();
  });

  test("the rating sentence names the season the team is shown in, and no other", async ({ page }) => {
    await page.goto(`${TEAM}?t=1&y=2012-13`);
    await waitForRating(page);
    await expect(page.getByText(/^In 2012-13 this team was really /)).toBeVisible();
    await expect(page.getByText(/^In 2025-26 this team was really /)).toHaveCount(0);
  });

  test("the picker's status line is there while the teams load, and says the count when they are in", async ({ page }) => {
    await page.goto(`${TEAM}?case=seasonLate`);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    // The one line is there when the dialog opens, and it is the same line when its text changes.
    await expect(dialog.getByRole("status")).toHaveCount(1);
    await expect(dialog.getByRole("status")).toHaveText(/teams in 2025-26\.$/);
    await dialog.getByLabel("Season").selectOption("2012-13");
    await expect(dialog.getByRole("status")).toHaveCount(1);
    await expect(dialog.getByRole("status")).toHaveText(/teams in 2012-13\.$/);
  });

  test("while a season loads, and after it fails, the status line is the only live region in the dialog", async ({ page }) => {
    // Both live regions would say the same words: the loading and error panels are not live themselves.
    const liveRegions = (dialog: Locator) => dialog.locator('[role="status"], [role="alert"], [aria-live]');
    await page.goto(`${TEAM}?case=seasonLate`);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("listbox", { name: /^Teams of 2025-26$/ })).toBeVisible();
    await dialog.getByRole("status").evaluate((el) => el.setAttribute("data-kept", "yes"));
    await dialog.getByLabel("Season").selectOption("2012-13");
    await expect(dialog.getByText("Loading the teams", { exact: true })).toBeVisible();
    // One read, not a retrying expect: the count must hold while the season is loading, not only once it has loaded.
    expect(await liveRegions(dialog).count()).toBe(1);
    expect(await liveRegions(dialog).getAttribute("data-kept")).toBe("yes");
    await expect(dialog.getByRole("listbox", { name: /^Teams of 2012-13$/ })).toBeVisible();
    await expect(liveRegions(dialog)).toHaveCount(1);
    await expect(liveRegions(dialog)).toHaveAttribute("data-kept", "yes");
  });

  test("after a season fails, the status line is still the only live region in the dialog", async ({ page }) => {
    const liveRegions = (dialog: Locator) => dialog.locator('[role="status"], [role="alert"], [aria-live]');
    await page.goto(`${TEAM}?case=seasonFails`);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("listbox", { name: /^Teams of 2025-26$/ })).toBeVisible();
    await dialog.getByRole("status").evaluate((el) => el.setAttribute("data-kept", "yes"));
    await dialog.getByLabel("Season").selectOption("2012-13");
    await expect(dialog.getByText("The teams did not load", { exact: true })).toBeVisible();
    await expect(liveRegions(dialog)).toHaveCount(1);
    await expect(liveRegions(dialog)).toHaveAttribute("data-kept", "yes");
  });

  test("another year of the same team drops the old rating at once, and its numbers stay off the page", async ({ page }) => {
    await page.goto(`${TEAM}?case=slow&t=1&y=2025-26`);
    await waitForRating(page);
    const title = page.getByRole("heading", { level: 1 });
    const hero = page.getByRole("region", { name: "Projected rating" });
    const oldTitle = await title.textContent();
    const oldHero = await hero.textContent();
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("option", { name: /Kestrels/ }).click();
    // While the new year's answer is worked out, no row of the players table keeps the old year's numbers:
    // each row says "No numbers yet", one per roster player (a board magnet is one per player).
    const players = await page.getByRole("button", { name: /Tap to pick up/ }).count();
    await expect(page.getByText("No numbers yet")).toHaveCount(players);
    await expect(title).not.toHaveText(oldTitle ?? "");
    // The same team id, another season: the 2025-26 rating must not be kept under the 2012-13 title.
    const label = page.getByText("Projected net rating, points per 100 possessions");
    await expect(label).toHaveCount(0, { timeout: 400 });
    expect(numbersIn(await hero.textContent())).not.toEqual(numbersIn(oldHero));
    await waitForRating(page);
    expect(numbersIn(await hero.textContent())).not.toEqual(numbersIn(oldHero));
  });

  test("after Retry the focus is on the season", async ({ page }) => {
    await page.goto(`${TEAM}?case=seasonFails`);
    await waitForRating(page);
    await buttonNamed(page, "Change team").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Season").selectOption("2012-13");
    await dialog.getByRole("button", { name: "Retry", exact: true }).click();
    await expect(dialog.getByLabel("Season")).toBeFocused();
  });

  test("each dialog says which editor it is for", async ({ page }) => {
    await page.goto(PAIR);
    await page.getByRole("button", { name: "Change team", exact: true }).first().click();
    await expect(page.getByRole("heading", { name: "Choose a team, home", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "Change team", exact: true }).nth(1).click();
    await expect(page.getByRole("heading", { name: "Choose a team, away", exact: true })).toBeVisible();
  });

  test("the page hears of a roster change, and not of the Change team dialog opening", async ({ page }) => {
    await page.goto(PAIR);
    const home = page.getByRole("region", { name: "Home team", exact: true });
    const changes = page.getByLabel("Home team changes", { exact: true });
    await expect(changes).toHaveText("0");
    // A floor magnet dragged to the home bench is one roster change, and only the home editor's.
    const leaving = home.locator('[data-zone="floor"][data-index] [data-player]').first();
    const benchTray = home.locator('[data-tray="bench"]');
    await leaving.scrollIntoViewIfNeeded();
    await benchTray.scrollIntoViewIfNeeded();
    const from = await centreOf(leaving, "the floor magnet");
    const to = await centreOf(benchTray, "the bench");
    await page.mouse.move(from.x, from.y);
    await page.mouse.down();
    await page.mouse.move(from.x + 3, from.y);
    await page.mouse.move(to.x, to.y, { steps: 14 });
    await page.mouse.up();
    await expect(changes).toHaveText("1");
    await page.getByRole("button", { name: "Change team", exact: true }).first().click();
    const dialog = page.getByRole("dialog");
    await expect(dialog.getByRole("listbox", { name: /^Teams of / })).toBeVisible();
    await dialog.getByRole("button", { name: "Close", exact: true }).click();
    await expect(dialog).toHaveCount(0);
    await expect(changes).toHaveText("1");
  });

  test("a magnet dragged from one editor onto the other's court changes neither", async ({ page }) => {
    await page.goto(PAIR);
    const home = page.getByRole("region", { name: "Home team", exact: true });
    const away = page.getByRole("region", { name: "Away team", exact: true });
    await expect(home).toBeVisible();
    const homeBefore = await home.textContent();
    const awayBefore = await away.textContent();
    const magnet = home.locator(`[data-player="${ALDOUS}"]`);
    const target = away.locator('[data-zone="floor"]').first();
    const from = await centreOf(magnet, "the magnet");
    const to = await centreOf(target, "the away court");
    await page.mouse.move(from.x, from.y);
    await page.mouse.down();
    await page.mouse.move(from.x + 3, from.y);
    await page.mouse.move(to.x, to.y, { steps: 14 });
    await page.mouse.up();
    await expect(home.locator(`[data-player="${ALDOUS}"]`)).toHaveCount(1);
    await expect(away.locator(`[data-player="${ALDOUS}"]`)).toHaveCount(0);
    expect(await home.textContent()).toBe(homeBefore);
    expect(await away.textContent()).toBe(awayBefore);
    await expect(home.getByRole("button", { name: "Undo", exact: true })).toHaveAttribute("aria-disabled", "true");
    await expect(away.getByRole("button", { name: "Undo", exact: true })).toHaveAttribute("aria-disabled", "true");
  });

  test("the same player can stand in both editors, and focus after a pick stays in its own editor", async ({ page }) => {
    await page.goto(PAIR);
    const away = page.getByRole("region", { name: "Away team", exact: true });
    // Free a place on the away floor: the magnet on its first occupied place goes to the bench.
    const occupied = away.locator('[data-zone="floor"][data-index]').filter({ has: page.locator("[data-player]") }).first();
    const freed = await occupied.getAttribute("data-index");
    const leaving = occupied.locator("[data-player]");
    const benchTray = away.locator('[data-tray="bench"]');
    await leaving.scrollIntoViewIfNeeded();
    await benchTray.scrollIntoViewIfNeeded();
    const from = await centreOf(leaving, "the floor magnet");
    const to = await centreOf(benchTray, "the bench");
    await page.mouse.move(from.x, from.y);
    await page.mouse.down();
    await page.mouse.move(from.x + 3, from.y);
    await page.mouse.move(to.x, to.y, { steps: 14 });
    await page.mouse.up();
    await expect(away.locator(`[data-zone="floor"][data-index="${freed}"] [data-player]`)).toHaveCount(0);
    await away.locator(`[data-zone="floor"][data-index="${freed}"]`).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await pickPlayer(page, "Quincy Aldous");
    const added = away.locator(`[data-player="${ALDOUS}"]`);
    await expect(added).toHaveCount(1);
    await expect(added).toBeFocused();
    await expect(page.getByRole("region", { name: "Home team", exact: true }).locator(`[data-player="${ALDOUS}"]`)).toHaveCount(1);
  });
});


test.describe("team builder play links, sample numbers", () => {
  const playLink = (page: Page, label: string) =>
    page.getByRole("link", { name: `${label} (opens in a new tab)`, exact: true });

  test("the two links open in a new tab and carry the team after a minutes change", async ({ page }) => {
    await page.goto(TEAM);
    await waitForRating(page);
    const simulator = playLink(page, "Play this team in the Simulator");
    const season = playLink(page, "Play a season with this team");
    await expect(simulator).toBeVisible();
    await expect(season).toBeVisible();
    await expect(simulator).toHaveAttribute("target", "_blank");
    await expect(season).toHaveAttribute("target", "_blank");
    const before = await simulator.getAttribute("href");
    await buttonNamed(page, "Change minutes").click();
    const list = page.getByRole("list", { name: "Players on the team" });
    await list.getByRole("slider").first().focus();
    await page.keyboard.press("ArrowRight");
    await expect(page.getByText("Everyone else shares the difference, so the team stays at 240.")).toBeVisible();
    await expect(simulator).not.toHaveAttribute("href", before ?? "");
    // The board writes its address a moment after the links change; each link must open with the same
    // players and minutes as that address.
    await expect(page).toHaveURL(/[?&]s=/);
    const board = new URL(page.url()).searchParams;
    const [opened] = await Promise.all([
      page.waitForEvent("popup"),
      simulator.press("Enter"),
    ]);
    await opened.waitForURL(/\/simulator\/\?/, { waitUntil: "commit" });
    const sim = new URL(opened.url()).searchParams;
    expect(new URL(opened.url()).pathname).toBe("/simulator/");
    expect(sim.get("h")).toBe(board.get("t"));
    expect(sim.get("hy")).toBe(board.get("y"));
    expect(sim.get("hs")).toBe(board.get("s"));
    await opened.close();
    const [seasonTab] = await Promise.all([
      page.waitForEvent("popup"),
      season.press("Enter"),
    ]);
    await seasonTab.waitForURL(/\/season\/\?/, { waitUntil: "commit" });
    const seasonParams = new URL(seasonTab.url()).searchParams;
    expect(new URL(seasonTab.url()).pathname).toBe("/season/");
    expect(seasonParams.get("t")).toBe(board.get("t"));
    expect(seasonParams.get("y")).toBe(board.get("y"));
    expect(seasonParams.get("s")).toBe(board.get("s"));
    expect(seasonParams.get("f")).toBe(board.get("f"));
    expect(seasonParams.get("in")).toBe(board.get("y"));
    await seasonTab.close();
    await expectNoSidewaysScroll(page);
  });
});
