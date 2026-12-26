import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";

const PAGE = "/parts/board/";
const TEAM = "Team builder board";
const EMPTY = "Board with empty spots";
const TRADE = "Trade lab";
const SWAP = "Player swap";
const NAMES = "Long names";

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** One board, as the group the table names for screen readers. */
function group(page: Page, name: string): Locator {
  return page.getByRole("group", { name });
}

/** One case on the page, as the section that holds it. */
function section(page: Page, name: string): Locator {
  return page.getByRole("region", { name });
}

/** A magnet, found by the name it starts with. Its accessible name also says where it is. */
function magnet(scope: Locator, name: string): Locator {
  return scope.getByRole("button", { name: new RegExp(`^${escapeRe(name)},`) });
}

/** The visible message of one case: the status line is read aloud, so it is not this paragraph. */
function visibleMessage(page: Page, caseName: string, text: string): Locator {
  return section(page, caseName).locator('p:not([role="status"])').filter({ hasText: text });
}

/**
 * The name of the focused control. A magnet's name is the hidden label in its first span; a place
 * has an aria-label; anything else is read from its text.
 */
async function focusedLabel(page: Page): Promise<string> {
  return page.evaluate(() => {
    const element = document.activeElement;
    if (element === null) return "";
    return (
      element.getAttribute("aria-label") ??
      element.querySelector(":scope > span")?.textContent ??
      element.textContent ??
      ""
    );
  });
}

/**
 * Presses Tab until the focused control's name starts with `name`, inside the board `boardName`
 * when one is given (several boards on the page may hold the same player).
 */
async function tabTo(page: Page, name: string, boardName?: string): Promise<void> {
  for (let presses = 0; presses < 150; presses += 1) {
    const focused = await page.evaluate(
      () => document.activeElement?.closest('[role="group"]')?.getAttribute("aria-label") ?? "",
    );
    if ((await focusedLabel(page)).startsWith(name) && (boardName === undefined || focused === boardName)) {
      return;
    }
    await page.keyboard.press("Tab");
  }
  throw new Error(`Tab never reached "${name}"`);
}

/** True when a name is cut short: its text is wider than the space the name is given. */
async function isCut(tag: Locator): Promise<boolean> {
  return tag.evaluate((el) => el.scrollWidth > el.clientWidth);
}

function centre(box: { x: number; y: number; width: number; height: number } | null) {
  if (box === null) throw new Error("the element has no box");
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

/**
 * A mouse drag past the 6px start distance. The board is scrolled into view first: a press
 * outside the window never reaches the magnet.
 */
async function dragWithMouse(
  page: Page,
  board: Locator,
  from: Locator,
  to: Locator | { x: number; y: number },
): Promise<void> {
  await board.scrollIntoViewIfNeeded();
  const start = centre(await from.boundingBox());
  const end = "x" in to ? to : centre(await to.boundingBox());
  await page.mouse.move(start.x, start.y);
  await page.mouse.down();
  await page.mouse.move(start.x + 3, start.y);
  await page.mouse.move(end.x, end.y, { steps: 14 });
  await page.mouse.up();
}

/** Touch input through the browser's own input pipeline, so touch-action and scrolling apply. */
async function touchPath(page: Page, points: { x: number; y: number }[]): Promise<void> {
  const [first, ...rest] = points;
  if (first === undefined) return;
  const session = await page.context().newCDPSession(page);
  await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [first] });
  for (const point of rest) {
    await session.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [point] });
  }
  await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await session.detach();
}

/** Points from `from` to `to`, the last one at `to`. */
function along(from: { x: number; y: number }, to: { x: number; y: number }, steps: number) {
  return Array.from({ length: steps }, (_, i) => ({
    x: from.x + ((to.x - from.x) * (i + 1)) / steps,
    y: from.y + ((to.y - from.y) * (i + 1)) / steps,
  }));
}

function swipe(from: { x: number; y: number }, to: { x: number; y: number }, steps = 12) {
  return [from, ...along(from, to, steps)];
}

/** A finger that goes down at `from`, holds until the magnet lifts, moves over `path` and lets go. */
async function holdAndDrag(page: Page, from: { x: number; y: number }, path: { x: number; y: number }[]): Promise<void> {
  const session = await page.context().newCDPSession(page);
  await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [from] });
  await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
  for (const point of path) {
    await session.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [point] });
  }
  await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await session.detach();
  await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
}

/** The middle of a magnet's name on a court: outside its disc and outside its button's own box. */
async function nameOf(scope: Locator, name: string): Promise<{ x: number; y: number }> {
  return centre(await magnet(scope, name).locator("[data-tag]").boundingBox());
}

/**
 * Starts the turn of the bench that a timer makes 250ms later, with no key and no pointer: real input
 * changes when the browser looks again at what is under a resting mouse, and so when a drag could end.
 */
async function turnBenchLater(page: Page): Promise<void> {
  await section(page, EMPTY)
    .getByRole("button", { name: "Turn the bench round later" })
    .evaluate((button) => (button instanceof HTMLElement ? button.click() : null));
}

/** The bench's players from left to right, by the last names on their magnets. */
async function benchOrder(board: Locator): Promise<string[]> {
  return board.getByRole("list", { name: "Bench" }).locator("[data-tag]").allTextContents();
}

test.describe("moving with the mouse", () => {
  test("a drag moves a magnet to an empty spot, announces it and keeps focus on it", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await dragWithMouse(
      page,
      board,
      magnet(board, "Dario Velasquez"),
      board.getByRole("button", { name: "Right corner, empty" }),
    );
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
    await expect(board.getByRole("status")).toHaveText("Dario Velasquez moved to the right corner.");
    await expect(visibleMessage(page, EMPTY, "Dario Velasquez moved to the right corner.")).toBeVisible();
    await expect.poll(() => focusedLabel(page)).toMatch(/^Dario Velasquez,/);
  });

  test("a click on a court magnet's name picks the magnet up", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const name = await nameOf(board, "Dario Velasquez");
    await page.mouse.click(name.x, name.y);
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
  });

  test("a mouse drag that starts on a court magnet's name moves the magnet", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const name = await nameOf(board, "Dario Velasquez");
    const grab = offsetFrom(await discOf(board, "Dario Velasquez"), name);
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await page.mouse.move(name.x, name.y);
    await page.mouse.down();
    await page.mouse.move(target.x + grab.x, target.y + grab.y, { steps: 10 });
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
  });

  test("the empty court beside a name is not part of the magnet", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const tag = await magnet(board, "Dario Velasquez").locator("[data-tag]").boundingBox();
    if (tag === null) throw new Error("the name has no box");
    await page.mouse.click(tag.x - 12, tag.y + tag.height / 2);
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "false");
  });

  test("a release off the board sends the magnet back and changes nothing", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const before = centre(await magnet(board, "Dario Velasquez").boundingBox());
    // A point on the page outside every board: the release is not over a place.
    await dragWithMouse(page, board, magnet(board, "Dario Velasquez"), { x: 4, y: 4 });
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(board.getByRole("status")).toHaveText("");
    await expect
      .poll(async () => centre(await magnet(board, "Dario Velasquez").boundingBox()).y)
      .toBeCloseTo(before.y, 0);
  });

  test("a refused drop says why and the magnet stays where it was", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await dragWithMouse(page, team, magnet(team, "Ilse Brannock"), magnet(team, "Dario Velasquez"));
    await expect(team.getByRole("status")).toHaveText("Ilse Brannock is injured and stays on the bench.");
    await expect(magnet(team, "Ilse Brannock")).toHaveAccessibleName(/on the bench/);
    await expect(magnet(team, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });
});

test.describe("moving by tap and by keyboard", () => {
  test("tap a magnet, then tap a place to move it; tap the magnet again to put it back", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    const dario = magnet(board, "Dario Velasquez");
    await dario.click();
    await expect(dario).toHaveAttribute("aria-pressed", "true");
    await expect(dario).toHaveAccessibleName(/^Dario Velasquez, position G, on the top\. Tap a place/);
    await board.getByRole("button", { name: "Put Dario Velasquez on the right corner" }).click();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
    await expect(board.getByRole("status")).toHaveText("Dario Velasquez moved to the right corner.");

    await magnet(board, "Ben Harlow").click();
    await magnet(board, "Ben Harlow").click();
    await expect(magnet(board, "Ben Harlow")).toHaveAttribute("aria-pressed", "false");
    await expect(board.getByRole("status")).toHaveText("Dario Velasquez moved to the right corner.");
  });

  test("Escape puts a picked magnet back and focus stays on it", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await magnet(board, "Ben Harlow").click();
    await expect(magnet(board, "Ben Harlow")).toHaveAttribute("aria-pressed", "true");
    await page.keyboard.press("Escape");
    await expect(magnet(board, "Ben Harlow")).toHaveAttribute("aria-pressed", "false");
    await expect.poll(() => focusedLabel(page)).toMatch(/^Ben Harlow,/);
  });

  test("Escape ends a pick wherever the focus is", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    const dario = magnet(board, "Dario Velasquez");
    await dario.click();
    await expect(dario).toHaveAttribute("aria-pressed", "true");
    await page.evaluate(() => (document.activeElement instanceof HTMLElement ? document.activeElement.blur() : null));
    await page.keyboard.press("Escape");
    await expect(dario).toHaveAttribute("aria-pressed", "false");
  });

  test("Tab to a magnet, Enter picks it up, Tab to a place, Enter drops it, focus follows", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await tabTo(page, "Dario Velasquez,", EMPTY);
    await page.keyboard.press("Enter");
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
    await tabTo(page, "Put Dario Velasquez on the right corner", EMPTY);
    await page.keyboard.press("Enter");
    await expect.poll(() => focusedLabel(page)).toMatch(/^Dario Velasquez,.*on the right corner/);
    await expect(board.getByRole("status")).toHaveText("Dario Velasquez moved to the right corner.");
  });

  test("a refusal by tap says why, and undo steps back one move at a time", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const undo = section(page, TEAM).getByRole("button", { name: "Undo" });
    await expect(undo).toHaveAttribute("aria-disabled", "true");

    await magnet(team, "Ilse Brannock").click();
    await team.getByRole("button", { name: "Put Ilse Brannock on the top, in place of Dario Velasquez" }).click();
    await expect(team.getByRole("status")).toHaveText("Ilse Brannock is injured and stays on the bench.");
    await expect(visibleMessage(page, TEAM, "Ilse Brannock is injured and stays on the bench.")).toBeVisible();
    await expect(undo).toHaveAttribute("aria-disabled", "true");

    await magnet(team, "Dario Velasquez").click();
    await team.getByRole("button", { name: "Put Dario Velasquez on the right wing, in place of Pell Ostrander" }).click();
    await expect(team.getByRole("status")).toHaveText("Dario Velasquez and Pell Ostrander changed places.");
    await magnet(team, "Ty Harlow").click();
    await team.getByRole("button", { name: "Put Ty Harlow on the top, in place of Pell Ostrander" }).click();
    await expect(team.getByRole("status")).toHaveText("Ty Harlow and Pell Ostrander changed places.");

    await undo.click();
    await expect(magnet(team, "Ty Harlow")).toHaveAccessibleName(/on the right corner/);
    await expect(magnet(team, "Pell Ostrander")).toHaveAccessibleName(/on the top/);
    await expect(team.getByRole("status")).toHaveText("Undone. Ty Harlow and Pell Ostrander changed places back.");
    await expect(undo).toBeFocused();

    await undo.click();
    await expect(magnet(team, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(magnet(team, "Pell Ostrander")).toHaveAccessibleName(/on the right wing/);
    await expect(team.getByRole("status")).toHaveText("Undone. Dario Velasquez and Pell Ostrander changed places back.");
    await expect(undo).toHaveAttribute("aria-disabled", "true");
  });

  test("a move to the same place adds no undo step", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await magnet(team, "J. Williams").click();
    await page.getByRole("button", { name: "Put J. Williams at the end of the bench" }).click();
    await expect(team.getByRole("status")).toHaveText("J. Williams stays where they are.");
    await expect(section(page, TEAM).getByRole("button", { name: "Undo" })).toHaveAttribute("aria-disabled", "true");
  });

  test("the same player cannot be added to the trade lane while already on a board", async ({ page }) => {
    await page.goto(PAGE);
    const trade = group(page, TRADE);
    await section(page, TRADE).getByRole("button", { name: "Add to trade lane" }).click();
    await expect(trade.getByRole("status")).toHaveText(
      "That player is already on this board, and cannot be added twice.",
    );
    await expect(magnet(trade, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });

  test("a player not on the board is added to the bench", async ({ page }) => {
    await page.goto(PAGE);
    const team = section(page, TEAM);
    await team.getByLabel("Player to add").selectOption({ label: "Owen Pike" });
    await team.getByRole("button", { name: "Add to bench" }).click();
    await expect(group(page, TEAM).getByRole("status")).toHaveText("Owen Pike added to the bench.");
  });
});

test.describe("the names and cases on the page", () => {
  test("a long name is whole when its tray has room, the full name is the accessible name and no title repeats it", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1360, height: 1000 });
    await page.goto(PAGE);
    const long = magnet(group(page, TEAM), "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    await expect(long).not.toHaveAttribute("title");
    await expect(long.getByText("Montgomery-Okonkwo-Lindqvist III", { exact: true })).toBeAttached();
    expect(await isCut(long.locator("[data-tag]")), "whole").toBe(false);
  });

  test("a long name on a tray that scrolls is cut with an ellipsis", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 700 });
    await page.goto(PAGE);
    const long = magnet(group(page, TEAM), "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    expect(await isCut(long.locator("[data-tag]")), "cut").toBe(true);
    await expect(long.locator("[data-tag]")).toHaveText("Montgomery-Okonkwo-Lindqvist III");
  });

  test("two players with one last name get initials", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await expect(team.getByText("Ja. Williams", { exact: true })).toBeVisible();
    await expect(team.getByText("J. Williams", { exact: true })).toBeVisible();
  });

  test("an unknown position and an unrated player are said in words, never as a number", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await expect(magnet(team, "Ilse Brannock")).toHaveAccessibleName(/position unknown/);
    const sami = magnet(team, "Sami Kowal");
    await expect(sami).toHaveAccessibleName(/no rating/);
    await expect(sami.getByText("no rating", { exact: true })).toBeAttached();
  });

  test("the test page is marked not for search, has a plain heading and says it is sample numbers", async ({
    page,
  }) => {
    await page.goto(PAGE);
    await expect(page.getByRole("heading", { level: 1, name: "Magnet board" })).toBeVisible();
    await expect(page.locator('meta[name="robots"]')).toHaveAttribute("content", /noindex/);
    await expect(page.getByText("Sample numbers.", { exact: false }).first()).toBeVisible();
  });
});

test.describe("touch", () => {
  test.use({ hasTouch: true });

  test("the page still scrolls when a finger starts on the floor or on a court magnet", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const floor = await group(page, TEAM).locator("svg").first().boundingBox();
    if (floor === null) throw new Error("the floor has no box");
    const corner = { x: floor.x + 6, y: floor.y + 6 };
    await touchPath(page, swipe(corner, { x: corner.x, y: corner.y - 160 }));
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(20);

    await page.evaluate(() => window.scrollTo(0, 0));
    const onMagnet = centre(await magnet(group(page, TEAM), "Dario Velasquez").boundingBox());
    await touchPath(page, swipe(onMagnet, { x: onMagnet.x, y: onMagnet.y - 160 }));
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(20);
    await expect(magnet(group(page, TEAM), "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });

  test("a finger that holds lifts the magnet, and a drag then moves it to an empty spot", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const from = await discOf(board, "Ben Harlow");
    const to = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [from] });
    await expect.poll(() => page.locator("[data-drag-layer]").count()).toBe(1);
    for (const point of along(from, to, 16)) {
      await session.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [point] });
    }
    await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await session.detach();
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the right corner/);
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
  });

  test("a finger that holds on a court magnet and goes straight down lifts it and drops it on the bench", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await team.scrollIntoViewIfNeeded();
    const disc = await discOf(team, "Dario Velasquez");
    const bench = centre(await team.getByRole("list", { name: "Bench" }).boundingBox());
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [disc] });
    await expect.poll(() => page.locator("[data-drag-layer]").count()).toBe(1);
    // Straight down: the finger never leaves the disc's column, so the page must not scroll.
    const scrollBefore = await page.evaluate(() => window.scrollY);
    for (const point of along(disc, { x: disc.x, y: bench.y }, 16)) {
      await session.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [point] });
    }
    await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await session.detach();
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(scrollBefore);
    await expect(magnet(team, "Dario Velasquez")).toHaveAccessibleName(/on the bench/);
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
  });

  test("a finger that holds on a bench magnet and moves sideways lifts it, and the bench does not slide", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 700 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const bench = team.getByRole("list", { name: "Bench" });
    await team.scrollIntoViewIfNeeded();
    const start = await shownDisc(team, "Sami Kowal");
    const before = await benchOrder(team);
    expect(before.slice(0, 3)).toEqual(["Montgomery-Okonkwo-Lindqvist III", "Brannock", "Kowalno rating"]);
    const brannock = await discOf(team, "Ilse Brannock");
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [start] });
    await expect.poll(() => page.locator("[data-drag-layer]").count()).toBe(1);
    // Far to the left, further than a bench that slides would need, then back onto the disc before that one.
    for (const point of [...along(start, { x: start.x - 120, y: start.y }, 12), ...along({ x: start.x - 120, y: start.y }, { x: brannock.x, y: start.y }, 4)]) {
      await session.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [point] });
    }
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    expect(await bench.evaluate((el) => el.scrollLeft)).toBe(0);
    await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await session.detach();
    await expect(magnet(team, "Sami Kowal")).toHaveAccessibleName(/on the bench/);
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    expect(await benchOrder(team)).toEqual(["Montgomery-Okonkwo-Lindqvist III", "Kowalno rating", "Brannock", ...before.slice(3)]);
  });

  for (const [side, order] of [
    ["left", ["Kowalno rating", "Montgomery-Okonkwo-Lindqvist III", "Brannock"]],
    ["right", ["Montgomery-Okonkwo-Lindqvist III", "Kowalno rating", "Brannock"]],
  ] as const) {
    test(`a drop in the gap between two bench players, ${side} of the middle, goes before the nearer one`, async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto(PAGE);
      const team = group(page, TEAM);
      await team.scrollIntoViewIfNeeded();
      const rest = (await benchOrder(team)).slice(3);
      const start = await discOf(team, "Sami Kowal");
      const thaddeus = await discOf(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III");
      const brannock = await discOf(team, "Ilse Brannock");
      const middle = (thaddeus.x + brannock.x) / 2;
      expect(brannock.x - middle, "the middle is out of reach of both discs").toBeGreaterThan(44);
      await holdAndDrag(page, start, along(start, { x: middle + (side === "left" ? -4 : 4), y: start.y }, 12));
      expect(await benchOrder(team)).toEqual([...order, ...rest]);
    });
  }

  test("a finger that holds a bench magnet keeps it when the bench turns by itself", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = await discOf(board, "Ben Harlow");
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [start] });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await turnBenchLater(page);
    await expect(board.getByRole("status")).toHaveText("Bench turned round.");
    for (const point of along(start, target, 14)) {
      await session.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [point] });
    }
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await session.detach();
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the right corner/);
  });

  test("a finger that scrolls before the hold leaves the magnet where it was, and a later mouse drag still works", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const from = centre(await magnet(board, "Dario Velasquez").boundingBox());
    await touchPath(page, swipe(from, { x: from.x, y: from.y - 40 }));
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await dragWithMouse(page, board, magnet(board, "Ben Harlow"), board.getByRole("button", { name: "Right corner, empty" }));
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the right corner/);
  });

  test("a slow tap, a finger held still past the hold time and lifted, picks the magnet up as a tap does", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const dario = await discOf(board, "Dario Velasquez");
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [dario] });
    await expect.poll(() => page.locator("[data-drag-layer]").count()).toBe(1);
    await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await session.detach();
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
  });

  for (const [travel, what] of [
    [2, "2px"],
    [6, "6px, as far as a tap may"],
  ] as const) {
    test(`a slow tap whose finger moves ${what}, still picks the magnet up`, async ({ page }) => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto(PAGE);
      const board = group(page, EMPTY);
      await board.scrollIntoViewIfNeeded();
      const dario = await discOf(board, "Dario Velasquez");
      await holdAndDrag(page, dario, [{ x: dario.x + travel, y: dario.y }]);
      await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
    });
  }

  test("a held finger that moves further than a tap may, and lets go on the same place, picks nobody up", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const dario = await discOf(board, "Dario Velasquez");
    await holdAndDrag(page, dario, [{ x: dario.x + 8, y: dario.y }]);
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "false");
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });

  test("a finger that holds on a court magnet's name lifts the magnet and moves it", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const name = await nameOf(board, "Dario Velasquez");
    const grab = offsetFrom(await discOf(board, "Dario Velasquez"), name);
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await holdAndDrag(page, name, along(name, { x: target.x + grab.x, y: target.y + grab.y }, 14));
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
  });

  test("the bench stays still when one of its magnets is lifted", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await team.scrollIntoViewIfNeeded();
    const places = () =>
      team
        .getByRole("list", { name: "Bench" })
        .locator("[data-player]")
        .evaluateAll((els) => els.map((el) => { const box = el.getBoundingClientRect(); return [box.left, box.top, box.width, box.height]; }));
    const before = await places();
    const sami = await discOf(team, "Sami Kowal");
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [sami] });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    expect(await places()).toEqual(before);
    await session.send("Input.dispatchTouchEvent", { type: "touchCancel", touchPoints: [] });
    await session.detach();
  });

  test("a tap picks a magnet up and a tap on a place moves it", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const dario = centre(await magnet(board, "Dario Velasquez").boundingBox());
    await page.touchscreen.tap(dario.x, dario.y);
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
    const target = centre(
      await board.getByRole("button", { name: "Put Dario Velasquez on the right corner" }).boundingBox(),
    );
    await page.touchscreen.tap(target.x, target.y);
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
  });

  test("a sideways swipe on a bench magnet scrolls the bench", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 700 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const bench = team.getByRole("list", { name: "Bench" });
    await team.scrollIntoViewIfNeeded();
    const start = await shownDisc(team, "Sami Kowal");
    await touchPath(page, swipe(start, { x: start.x - 120, y: start.y }));
    await expect.poll(() => bench.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0);
    await expect(magnet(team, "Sami Kowal")).toHaveAccessibleName(/on the bench/);
  });
});

/** The magnet in the air, read where it is drawn. Null when no magnet is lifted. */
async function lifted(page: Page): Promise<{
  x: number;
  y: number;
  onTop: boolean;
  fixed: boolean;
  transition: string;
  userSelect: string;
} | null> {
  return page.evaluate(() => {
    const layer = document.querySelector<HTMLElement>("[data-drag-layer]");
    if (layer === null) return null;
    const box = layer.getBoundingClientRect();
    const style = getComputedStyle(layer);
    return {
      x: box.left + box.width / 2,
      y: box.top + box.height / 2,
      onTop: document.body.lastElementChild === layer,
      fixed: style.position === "fixed",
      transition: style.transitionDuration,
      userSelect: style.userSelect,
    };
  });
}

/** The point a magnet is held at, measured from its disc: where the pointer went down, offset from the disc centre. */
async function discOf(scope: Locator, name: string): Promise<{ x: number; y: number }> {
  return centre(await magnet(scope, name).locator("[data-disc]").boundingBox());
}

/**
 * The centre of a bench magnet's disc, or the last point the bench still shows of it. The gutter
 * beside a scrolling bench cuts its right edge, and a finger cannot start on the cut-off part.
 */
async function shownDisc(scope: Locator, name: string): Promise<{ x: number; y: number }> {
  const disc = await discOf(scope, name);
  const list = await scope.getByRole("list", { name: "Bench" }).boundingBox();
  if (list === null) throw new Error("no bench");
  return { x: Math.min(disc.x, list.x + list.width - 6), y: disc.y };
}

/** The offset from one point to another: how far the disc centre is from where the pointer went down. */
function offsetFrom(from: { x: number; y: number }, to: { x: number; y: number }): { x: number; y: number } {
  return { x: to.x - from.x, y: to.y - from.y };
}

test.describe("a drag, and where the magnet is drawn", () => {
  test("a magnet dragged from the bench over the court and over a taken spot stays on top, under the pointer", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    // The magnet keeps the offset it had where it was grabbed: the pointer is not always at its centre.
    const grab = offsetFrom(start, centre(await magnet(board, "Ben Harlow").locator("[data-disc]").boundingBox()));
    const empty = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    const taken = centre(await magnet(board, "Dario Velasquez").locator("[data-disc]").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 10, start.y);
    const path = [...along(start, empty, 10), ...along(empty, taken, 10)];
    for (const point of path) {
      await page.mouse.move(point.x, point.y);
      const state = await lifted(page);
      expect(state, `no magnet in the air at ${point.x},${point.y}`).not.toBeNull();
      expect(Math.abs((state?.x ?? 0) - (point.x + grab.x)), "x under the pointer").toBeLessThanOrEqual(2);
      expect(Math.abs((state?.y ?? 0) - (point.y + grab.y)), "y under the pointer").toBeLessThanOrEqual(2);
      expect(state?.onTop, "drawn last, above the court and tray").toBe(true);
      expect(state?.fixed, "fixed to the page").toBe(true);
    }
    await page.mouse.up();
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the top/);
  });

  test("the magnet in the air is what the pointer lands on, not a layer hidden behind the page", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    const empty = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(empty.x, empty.y, { steps: 8 });
    // A layer with pointer-events none cannot be found by hit testing, so the pixel is read instead:
    // inside the disc in the air, the colour is the disc's own, not the court's or the page's.
    const disc = page.locator("[data-drag-layer] [data-disc]");
    const box = await disc.boundingBox();
    if (box === null) throw new Error("the disc in the air has no box");
    // Low in the disc, under the letter and over the maple, so a layer hidden under the court shows the wood.
    const probe = { x: box.x + box.width / 2, y: box.y + box.height * 0.85 };
    const expected = await disc.evaluate((el) => getComputedStyle(el).backgroundColor);
    const png = await page.screenshot({ clip: { x: probe.x, y: probe.y, width: 1, height: 1 } });
    const pixel = await page.evaluate(async (base64) => {
      const image = new Image();
      image.src = `data:image/png;base64,${base64}`;
      await image.decode();
      const canvas = document.createElement("canvas");
      canvas.width = 1;
      canvas.height = 1;
      const context = canvas.getContext("2d");
      if (context === null) throw new Error("no canvas");
      context.drawImage(image, 0, 0);
      const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
      return [r, g, b];
    }, png.toString("base64"));
    const [er, eg, eb] = parseRgb(expected);
    for (const [i, channel] of [er, eg, eb].entries()) {
      expect(Math.abs((pixel[i] ?? -999) - (channel ?? 0)), `channel ${i} of the pixel on the disc in the air`).toBeLessThanOrEqual(4);
    }
    await page.mouse.up();
  });

  test("a magnet dropped back on its own place is not picked up by the click that follows", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 10, { steps: 4 });
    await page.mouse.move(start.x, start.y, { steps: 4 });
    await page.mouse.up();
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await expect(magnet(board, "Ben Harlow")).toHaveAttribute("aria-pressed", "false");
    await expect(board.getByRole("status")).toHaveText("");
  });

  test("a magnet follows the pointer off the board while held, and goes back when let go outside every board", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    const grab = offsetFrom(start, centre(await magnet(board, "Dario Velasquez").locator("[data-disc]").boundingBox()));
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    for (const point of [{ x: start.x - 60, y: start.y - 80 }, { x: 4, y: 4 }]) {
      await page.mouse.move(point.x, point.y, { steps: 6 });
      const state = await lifted(page);
      expect(Math.abs((state?.x ?? -999) - (point.x + grab.x))).toBeLessThanOrEqual(2);
      expect(Math.abs((state?.y ?? -999) - (point.y + grab.y))).toBeLessThanOrEqual(2);
    }
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(board.getByRole("status")).toHaveText("");
  });

  test("a magnet dropped on a place of another board goes back, and nobody on either board moves", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1360, height: 2400 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const board = group(page, EMPTY);
    await dragWithMouse(page, board, magnet(board, "Dario Velasquez"), magnet(team, "Ty Harlow"));
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(board.getByRole("status")).toHaveText("");
    await expect(magnet(team, "Ty Harlow")).toHaveAccessibleName(/on the right corner/);
    await expect(team.getByRole("status")).toHaveText("");
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
  });

  test("a mouse that reports no button held ends the press, and nothing follows the pointer afterwards", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchMouseEvent", { type: "mousePressed", x: start.x, y: start.y, button: "left", buttons: 1, clickCount: 1 });
    await session.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: start.x + 20, y: start.y, button: "left", buttons: 1 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await session.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: target.x, y: target.y, button: "none", buttons: 0 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await session.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: start.x, y: start.y, button: "none", buttons: 0 });
    await session.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: target.x, y: target.y, button: "none", buttons: 0 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the bench/);
    await session.detach();
  });

  test("a right-button press does not pick a magnet up", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down({ button: "right" });
    await page.mouse.move(start.x + 40, start.y + 20, { steps: 6 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await page.mouse.up({ button: "right" });
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the bench/);
  });

  test("a mouse drag starts after 6px of travel, not before", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 4, start.y);
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await page.mouse.move(start.x + 12, start.y);
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await page.mouse.up();
  });

  test("Escape cancels a drag wherever the focus is", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 30, { steps: 4 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await page.evaluate(() => (document.activeElement instanceof HTMLElement ? document.activeElement.blur() : null));
    await page.keyboard.press("Escape");
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(board.getByRole("status")).toHaveText("");
  });

  test("Escape during a drag, then a release on the same magnet, does not pick it up", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 30, { steps: 4 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await page.keyboard.press("Escape");
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    // Back over the magnet and let go there: the browser's click must not count as a tap.
    await page.mouse.move(start.x, start.y, { steps: 4 });
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "false");
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });

  test("a drag over a place shows that place as the drop", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 10, start.y, { steps: 2 });
    await page.mouse.move(target.x, target.y, { steps: 8 });
    await expect(board.locator("[data-over]")).toHaveCount(1);
    await page.mouse.up();
    await expect(board.locator("[data-over]")).toHaveCount(0);
  });

  test("while dragging the magnet has no transition and the table takes no text selection", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 10, { steps: 4 });
    const state = await lifted(page);
    expect(state?.transition).toBe("0s");
    expect(state?.userSelect).toBe("none");
    expect(await board.evaluate((el) => getComputedStyle(el).userSelect)).toBe("none");
    await page.mouse.up();
  });

  test("a page scroll during a drag is counted in: the drop is judged where the places are after it", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1360, height: 700 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 20, start.y, { steps: 2 });
    await page.evaluate(() => window.scrollBy(0, 60));
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await page.mouse.move(target.x, target.y, { steps: 8 });
    await page.mouse.up();
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the right corner/);
  });

  test("a big court disc dropped on the bench's end slot goes to the end, not in front of the last player", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1360, height: 1000 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await team.scrollIntoViewIfNeeded();
    const bench = team.getByRole("list", { name: "Bench" });
    const start = centre(await magnet(team, "Dario Velasquez").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 10, start.y, { steps: 2 });
    // The end slot is drawn only while a drag is under way, so it is found after the drag starts.
    // The pointer is nearer the end slot than the last player, but the last player is within reach too.
    const end = centre(await bench.getByRole("button").last().boundingBox());
    await page.mouse.move(end.x - 28, end.y, { steps: 10 });
    await page.mouse.up();
    await expect(magnet(team, "Dario Velasquez")).toHaveAccessibleName(/on the bench/);
    await expect(bench.getByRole("button").last()).toHaveAccessibleName(/^Dario Velasquez,/);
  });

  test("a page scroll during a drag moves the drop highlight with the places, with no pointer move", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 700 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    const empty = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 10, start.y, { steps: 2 });
    await page.mouse.move(empty.x, empty.y, { steps: 8 });
    await expect(board.locator("[data-over]")).toHaveCount(1);
    // The disc stays under the pointer while the page moves the places away from it.
    await page.evaluate(() => window.scrollBy(0, 200));
    await expect(board.locator("[data-over]")).toHaveCount(0);
    await page.mouse.up();
  });

  test("a drop counts by the disc's centre, not the pointer", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 1000 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await team.scrollIntoViewIfNeeded();
    const thaddeus = magnet(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    const tag = await thaddeus.getByText("Montgomery-Okonkwo-Lindqvist III", { exact: true }).boundingBox();
    if (tag === null) throw new Error("the tag has no box");
    const grab = { x: tag.x + tag.width - 3, y: tag.y + tag.height / 2 };
    const disc = await discOf(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    const pell = await discOf(team, "Pell Ostrander");
    const offset = { x: grab.x - disc.x, y: grab.y - disc.y };

    // The pointer is on Pell, but the disc is about 60px away from Pell's: nothing happens.
    await page.mouse.move(grab.x, grab.y);
    await page.mouse.down();
    await page.mouse.move(grab.x + 12, grab.y, { steps: 2 });
    await page.mouse.move(pell.x, pell.y, { steps: 8 });
    await page.mouse.up();
    await expect(magnet(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III")).toHaveAccessibleName(/on the bench/);
    await expect(magnet(team, "Pell Ostrander")).toHaveAccessibleName(/on the right wing/);

    // The pointer is about 60px from Pell, but the disc is on Pell: they change places.
    const far = { x: pell.x + offset.x, y: pell.y + offset.y };
    await page.mouse.move(grab.x, grab.y);
    await page.mouse.down();
    await page.mouse.move(grab.x + 12, grab.y, { steps: 2 });
    await page.mouse.move(far.x, far.y, { steps: 8 });
    await page.mouse.up();
    await expect(magnet(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III")).toHaveAccessibleName(/on the right wing/);
    await expect(magnet(team, "Pell Ostrander")).toHaveAccessibleName(/on the bench/);
  });
});

test.describe("touch holds", () => {
  test.use({ hasTouch: true });

  test("a finger that holds lifts the magnet in a layer that is drawn on top", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const from = centre(await magnet(board, "Dario Velasquez").boundingBox());
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [from] });
    await expect.poll(() => page.locator("[data-drag-layer]").count()).toBe(1);
    const state = await lifted(page);
    expect(Math.abs((state?.x ?? -999) - from.x)).toBeLessThanOrEqual(2);
    expect(state?.onTop).toBe(true);
    await session.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await session.detach();
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
  });

  test("a touch the browser cancels while the magnet is held gives it back, and nothing moves", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const from = await discOf(board, "Dario Velasquez");
    const session = await page.context().newCDPSession(page);
    await session.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [from] });
    await expect.poll(() => page.locator("[data-drag-layer]").count()).toBe(1);
    await session.send("Input.dispatchTouchEvent", { type: "touchCancel", touchPoints: [] });
    await session.detach();
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "false");
    // No click follows a cancelled touch, so the next press of a key is a key press and counts.
    await magnet(board, "Dario Velasquez").focus();
    await page.keyboard.press("Enter");
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
  });
});

test.describe("the page's own rules and messages", () => {
  test("two adds in one handler both count", async ({ page }) => {
    await page.goto(PAGE);
    const trade = section(page, TRADE);
    await trade.getByLabel("Player to add").selectOption({ label: "Ben Harlow" });
    await trade.getByRole("button", { name: "Add two to trade lane" }).click();
    await expect(magnet(group(page, TRADE), "Ben Harlow")).toHaveAccessibleName(/on the trade lane/);
    await expect(magnet(group(page, TRADE), "Ty Harlow")).toHaveAccessibleName(/on the trade lane/);
  });

  test("a picked bench player stays picked when somebody before that player leaves the bench", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await magnet(board, "Ty Harlow").click();
    await expect(magnet(board, "Ty Harlow")).toHaveAttribute("aria-pressed", "true");
    // Ben is before Ty on the bench; dragging Ben to the court is somebody else's move. While Ty is
    // picked, Ben's name is the drop label, so the bench finds Ben by that name.
    await dragWithMouse(page, board, board.getByRole("button", { name: /Ben Harlow/ }), board.getByRole("button", { name: /right corner/ }));
    await expect(board.getByRole("status")).toHaveText("Ben Harlow moved to the right corner.");
    await expect(magnet(board, "Ty Harlow")).toHaveAttribute("aria-pressed", "true");
  });

  test("replace ends a pick of a player it moves", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    const dario = magnet(board, "Dario Velasquez");
    await dario.click();
    await expect(dario).toHaveAttribute("aria-pressed", "true");
    await section(page, EMPTY).getByRole("button", { name: "Set sample line-up" }).click();
    await expect(dario).toHaveAccessibleName(/on the right corner/);
    await expect(dario).toHaveAttribute("aria-pressed", "false");
    await expect(board.getByRole("status")).toHaveText("Sample line-up set.");
  });

  test("replace during a drag ends the drag, and the magnet is not moved again on release", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 10, { steps: 4 });
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await section(page, EMPTY).getByRole("button", { name: "Set sample line-up" }).focus();
    await page.keyboard.press("Enter");
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
    // The magnet is no longer in the air, so a key press on it counts, even with the button still down.
    await magnet(board, "Dario Velasquez").focus();
    await page.keyboard.press("Enter");
    await expect(magnet(board, "Dario Velasquez")).toHaveAttribute("aria-pressed", "true");
    await page.keyboard.press("Escape");
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
  });

  test("a pick is kept when a replace changes the order of the bench", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await magnet(board, "Ty Harlow").click();
    expect(await benchOrder(board)).toEqual(["B. Harlow", "T. Harlow"]);
    await section(page, EMPTY).getByRole("button", { name: "Turn the bench round", exact: true }).click();
    expect(await benchOrder(board)).toEqual(["T. Harlow", "B. Harlow"]);
    await expect(magnet(board, "Ty Harlow")).toHaveAttribute("aria-pressed", "true");
    await board.getByRole("button", { name: "Put Ty Harlow on the right corner" }).click();
    await expect(magnet(board, "Ty Harlow")).toHaveAccessibleName(/on the right corner/);
  });

  for (const name of ["Ty Harlow", "Ben Harlow"]) {
    test(`a drag of ${name} goes on when the order of the bench changes under it`, async ({ page }) => {
      await page.goto(PAGE);
      const board = group(page, EMPTY);
      await board.scrollIntoViewIfNeeded();
      const start = await discOf(board, name);
      const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
      await page.mouse.move(start.x, start.y);
      await page.mouse.down();
      await page.mouse.move(start.x + 30, start.y - 20, { steps: 4 });
      await section(page, EMPTY).getByRole("button", { name: "Turn the bench round", exact: true }).focus();
      await page.keyboard.press("Enter");
      await expect(board.getByRole("status")).toHaveText("Bench turned round.");
      await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
      await page.mouse.move(target.x, target.y, { steps: 8 });
      await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
      await page.mouse.up();
      await expect(magnet(board, name)).toHaveAccessibleName(/on the right corner/);
    });
  }

  test("a drag goes on when the bench turns by itself while the mouse is at rest", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = await discOf(board, "Ben Harlow");
    const target = centre(await board.getByRole("button", { name: "Right corner, empty" }).boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y - 20, { steps: 4 });
    // Until the turn, and for two frames after it, the mouse rests.
    await turnBenchLater(page);
    await expect(board.getByRole("status")).toHaveText("Bench turned round.");
    // The browser takes a lost pointer away with its next frame, so two frames pass before the check.
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    await expect(page.locator("[data-drag-layer]")).toHaveCount(1);
    await page.mouse.move(target.x, target.y, { steps: 8 });
    await page.mouse.up();
    await expect(magnet(board, "Ben Harlow")).toHaveAccessibleName(/on the right corner/);
  });

  test("after the bench turned under a drag, the player can be dropped where they were before", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    expect(await benchOrder(board)).toEqual(["B. Harlow", "T. Harlow"]);
    const start = await discOf(board, "Ben Harlow");
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y - 20, { steps: 4 });
    await section(page, EMPTY).getByRole("button", { name: "Turn the bench round", exact: true }).focus();
    await page.keyboard.press("Enter");
    await expect.poll(() => benchOrder(board)).toEqual(["T. Harlow", "B. Harlow"]);
    // Ben was first. Now Ty is, so a drop on Ty puts Ben first again.
    const first = await discOf(board, "Ty Harlow");
    await page.mouse.move(first.x, first.y, { steps: 6 });
    await page.mouse.up();
    await expect.poll(() => benchOrder(board)).toEqual(["B. Harlow", "T. Harlow"]);
    await expect(board.getByRole("status")).not.toHaveText("Bench turned round.");
  });

  test("a replace with the same placement adds no undo step", async ({ page }) => {
    await page.goto(PAGE);
    const empty = section(page, EMPTY);
    await empty.getByRole("button", { name: "Set sample line-up" }).click();
    await empty.getByRole("button", { name: "Set sample line-up" }).click();
    await empty.getByRole("button", { name: "Undo" }).click();
    await expect(magnet(group(page, EMPTY), "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(empty.getByRole("button", { name: "Undo" })).toHaveAttribute("aria-disabled", "true");
  });

  test("the same message said twice is announced twice, by the same live region", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const refuse = async () => {
      await magnet(team, "Ilse Brannock").click();
      await team.getByRole("button", { name: "Put Ilse Brannock on the top, in place of Dario Velasquez" }).click();
    };
    await refuse();
    const first = await team.getByRole("status").locator("span").elementHandle();
    await refuse();
    await expect(team.getByRole("status")).toHaveText("Ilse Brannock is injured and stays on the bench.");
    expect(await first?.evaluate((el) => el.isConnected)).toBe(false);
    await expect(team.getByRole("status")).toHaveCount(1);
  });

  test("a court name is never lowercased, and places on a two court table name their court", async ({ page }) => {
    await page.goto(PAGE);
    const trade = group(page, TRADE);
    await expect(trade.getByRole("button", { name: "Home, right corner, empty" })).toBeVisible();
    await expect(trade.getByRole("button", { name: "Boston, right corner, empty" })).toBeVisible();
    await magnet(trade, "Dario Velasquez").click();
    await trade.getByRole("button", { name: "Put Dario Velasquez on the right corner of Boston" }).click();
    await expect(trade.getByRole("status")).toHaveText("Dario Velasquez moved to the right corner of Boston.");
    await expect(trade.getByText(/boston/)).toHaveCount(0);
  });

  test("an empty place pressed with nothing picked up is reported to the page", async ({ page }) => {
    await page.goto(PAGE);
    await section(page, EMPTY).getByRole("button", { name: "Left wing, empty" }).click();
    await expect(section(page, EMPTY).getByText("Empty place pressed: floor 3.")).toBeVisible();
    await expect(group(page, EMPTY).getByRole("status")).toHaveText("");
  });

  test("a guard sees the player a move would change places with", async ({ page }) => {
    await page.goto(PAGE);
    const swap = group(page, "Player swap");
    await magnet(swap, "Dario Velasquez").click();
    await swap.getByRole("button", { name: "Put Dario Velasquez on the left wing, in place of Ben Harlow" }).click();
    await expect(swap.getByRole("status")).toHaveText("Ben Harlow is resting, so nobody changes places with Ben Harlow.");
    await expect(magnet(swap, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });
});

/**
 * How wide the page is, whichever box scrolls: the document can stay at the window's width while its
 * body is wider.
 */
async function pageWidth(page: Page): Promise<number> {
  return page.evaluate(() =>
    Math.max((document.scrollingElement ?? document.documentElement).scrollWidth, document.body.scrollWidth),
  );
}

/** Court widths the names are tested at: the smallest and largest, a phone's, and those either side of a step. */
const COURT_WIDTHS = [240, 264, 288, 299, 300, 320, 340, 358, 376, 420, 460, 499, 500, 560, 620, 668, 700, 760];

/**
 * Gives a board each width in turn and lists what goes wrong there: two of its name tags, discs or
 * places that come within 1.5px of each other, or one that leaves the court. A tag holds the "no
 * rating" line, so that line is in its box. A magnet's own disc and tag are 2px or more apart too.
 */
async function touching(board: Locator, widths: readonly number[]): Promise<string[]> {
  return board.evaluate((table, sizes) => {
    const found: string[] = [];
    if (!(table instanceof HTMLElement)) throw new Error("the board is not an HTML element");
    for (const size of sizes) {
      table.style.width = `${size}px`;
      const court = table.querySelector("[data-court]")?.getBoundingClientRect();
      if (court === undefined) throw new Error("no court");
      if (Math.abs(court.width - size) > 0.1) throw new Error(`the court is ${court.width}px, not ${size}px`);
      const drawn = Array.from(table.querySelectorAll("[data-court] [data-disc], [data-court] [data-tag], [data-court] span")).filter(
        (part) => part.matches("[data-disc], [data-tag]") || part.textContent === "no rating",
      );
      const parts = drawn.map((part) => ({
        name: `${part.closest("[data-index]")?.getAttribute("data-index") ?? "?"} ${part.textContent ?? ""}`,
        element: part,
        box: part.getBoundingClientRect(),
      }));
      for (const [i, a] of parts.entries()) {
        const { left, right, top, bottom } = a.box;
        if (left < court.left - 0.1 || right > court.right + 0.1 || top < court.top || bottom > court.bottom - 3.9) {
          found.push(`${size}px: ${a.name} leaves the court`);
        }
        for (const b of parts.slice(i + 1)) {
          if (a.element.contains(b.element)) continue;
          const apart = Math.max(b.box.left - right, left - b.box.right, b.box.top - bottom, top - b.box.bottom);
          if (apart < 1.5) found.push(`${size}px: ${a.name} and ${b.name} are ${apart.toFixed(1)}px apart`);
        }
      }
    }
    table.style.width = "";
    return found;
  }, widths);
}

/** Which of the five places on the names board hold a player with no rating. */
const UNRATED_MIXES: readonly (readonly number[])[] = [[], [1, 2, 3, 4, 5], [1], [2], [3], [4], [5], [1, 4], [2, 3], [3, 5]];

test.describe("long names on the court", () => {
  for (const names of ["real long names", "the longest names"] as const) {
    test(`with ${names}, rated or not, nothing touches at any court width`, async ({ page }) => {
      await page.setViewportSize({ width: 1360, height: 900 });
      await page.goto(PAGE);
      const controls = section(page, NAMES);
      if (names === "the longest names") await controls.getByRole("button", { name: "Show the longest names" }).click();
      for (const mix of UNRATED_MIXES) {
        for (let place = 1; place <= 5; place += 1) {
          await controls.getByLabel(`Place ${place} has no rating`).setChecked(mix.includes(place));
        }
        await expect(group(page, NAMES).getByText("no rating", { exact: true })).toHaveCount(mix.length);
        expect(await touching(group(page, NAMES), COURT_WIDTHS), `no rating on places ${mix.join(", ") || "none"}`).toEqual([]);
      }
    });
  }

  test("a name that is cut ends in an ellipsis, and the longest names are cut on a phone", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    await section(page, NAMES).getByRole("button", { name: "Show the longest names" }).click();
    const tags = group(page, NAMES).locator("[data-tag]");
    await expect(tags).toHaveCount(5);
    for (const tag of await tags.all()) {
      const text = (await tag.textContent()) ?? "";
      await expect(tag, text).toHaveCSS("text-overflow", "ellipsis");
      await expect(tag, text).toHaveCSS("overflow-x", "hidden");
    }
    // The names on the wings and the block have less room than they need; the top has the whole court.
    for (const index of [1, 2, 3, 4]) expect(await isCut(tags.nth(index)), `place ${index + 1}`).toBe(true);
  });

  test("on a phone Gilgeous-Alexander is whole on the top place, with a rating and without", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const shai = magnet(group(page, NAMES), "Shai Gilgeous-Alexander").locator("[data-tag]");
    expect(await isCut(shai), "rated").toBe(false);
    for (let place = 1; place <= 5; place += 1) {
      await section(page, NAMES).getByLabel(`Place ${place} has no rating`).check();
    }
    await expect(shai).toContainText("no rating");
    expect(await isCut(shai), "with no ratings on the court").toBe(false);
  });

  test("no rating is a line of the dark tag, and reads at 4.5:1 or more on it", async ({ page }) => {
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(PAGE);
      await section(page, NAMES).getByLabel("Place 3 has no rating").check();
      const line = group(page, NAMES).getByText("no rating", { exact: true });
      const drawn = await line.evaluate((el) => {
        // The first box behind the words that is painted: what the words are read against.
        let behind: Element | null = el;
        while (behind !== null && getComputedStyle(behind).backgroundColor === "rgba(0, 0, 0, 0)") behind = behind.parentElement;
        const words = el.getBoundingClientRect();
        const box = behind?.getBoundingClientRect();
        return {
          ink: getComputedStyle(el).color,
          behind: behind === null ? "none" : getComputedStyle(behind).backgroundColor,
          inside:
            box !== undefined &&
            words.left >= box.left && words.right <= box.right && words.top >= box.top - 0.5 && words.bottom <= box.bottom + 0.5,
        };
      });
      expect(drawn.behind, `${scheme}: the words stand on the tag`).toBe(await drawnColour(page, "var(--tag)"));
      expect(drawn.inside, `${scheme}: the words are inside the tag`).toBe(true);
      expect(contrast(drawn.ink, drawn.behind), `${scheme}: no rating on the tag`).toBeGreaterThanOrEqual(4.5);
    }
  });
});

test.describe("layout", () => {
  for (const width of [320, 390, 768, 1360]) {
    test(`at ${width}px the page is no wider than the window, nothing overlaps, and no name leaves or touches another`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      expect(await pageWidth(page), "page width").toBeLessThanOrEqual(width);
      for (const name of [TEAM, TRADE]) {
        const courts = await group(page, name).locator("[data-court]").evaluateAll((els) =>
          els.map((el) => {
            const rect = el.getBoundingClientRect();
            return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
          }),
        );
        const tags = await group(page, name).locator("[data-court] [data-tag]").evaluateAll((els) =>
          els.map((el) => {
            const rect = el.getBoundingClientRect();
            return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
          }),
        );
        expect(tags.length, `${name}: tags on the courts`).toBeGreaterThan(0);
        for (const [i, tag] of tags.entries()) {
          const inside = courts.some(
            (c) => tag.left >= c.left - 0.5 && tag.right <= c.right + 0.5 && tag.top >= c.top - 0.5 && tag.bottom <= c.bottom + 0.5,
          );
          expect(inside, `${name}: tag ${i} leaves its court at ${width}px`).toBe(true);
          for (const [j, other] of tags.entries()) {
            if (j <= i) continue;
            // Two tags that come within 2px of each other count as touching.
            const touch =
              tag.left < other.right + 2 && other.left < tag.right + 2 && tag.top < other.bottom + 2 && other.top < tag.bottom + 2;
            expect(touch, `${name}: tags ${i} and ${j} touch at ${width}px`).toBe(false);
          }
        }
      }
      for (const name of [TEAM, EMPTY, TRADE, SWAP]) {
        const boxes = await group(page, name)
          .locator("[data-zone] > button")
          .evaluateAll((buttons) =>
            buttons.map((button) => {
              const rect = button.getBoundingClientRect();
              return { left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
            }),
          );
        expect(boxes.length).toBeGreaterThan(0);
        for (let i = 0; i < boxes.length; i += 1) {
          for (let j = i + 1; j < boxes.length; j += 1) {
            const a = boxes[i];
            const b = boxes[j];
            if (a === undefined || b === undefined) continue;
            const overlap = a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
            expect(overlap, `${name}: places ${i} and ${j} overlap at ${width}px`).toBe(false);
          }
        }
      }
    });
  }
});

test("reduced motion turns the magnet's own motion off", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(PAGE);
  const duration = await magnet(group(page, TEAM), "Dario Velasquez").evaluate(
    (el) => parseFloat(getComputedStyle(el).transitionDuration),
  );
  expect(duration).toBeLessThanOrEqual(0.001);
});

test("the board passes axe in light and dark, on a phone and a desktop width", async ({ page }) => {
  for (const scheme of ["light", "dark"] as const) {
    for (const width of [390, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(PAGE);
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations, `${scheme} at ${width}px`).toEqual([]);
    }
  }
});

/** Parses a colour as the browser computes it ("rgb(r, g, b)" or "rgba(r, g, b, a)"). */
function parseRgb(text: string): [number, number, number] {
  const match = /rgba?\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)/.exec(text);
  if (match === null) throw new Error(`not a colour: ${text}`);
  return [Number(match[1]), Number(match[2]), Number(match[3])];
}

/** WCAG relative luminance of a computed colour. */
function luminance(text: string): number {
  const [r, g, b] = parseRgb(text).map((channel) => {
    const s = channel / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * (r ?? 0) + 0.7152 * (g ?? 0) + 0.0722 * (b ?? 0);
}

/** WCAG contrast ratio between two computed colours. */
function contrast(a: string, b: string): number {
  const la = luminance(a);
  const lb = luminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** The colour a CSS colour value (a token such as var(--card)) draws as on this page. */
async function drawnColour(page: Page, value: string): Promise<string> {
  return page.evaluate((v) => {
    const probe = document.createElement("div");
    probe.style.background = v;
    document.body.append(probe);
    const colour = getComputedStyle(probe).backgroundColor;
    probe.remove();
    return colour;
  }, value);
}

/** The colours the browser draws for a disc's edge, its focus or picked outline, and its halo. */
async function edgeOf(disc: Locator): Promise<{ border: string; outline: string; outlineStyle: string; outlineWidth: number; halo: string | null }> {
  return disc.evaluate((el) => {
    const style = getComputedStyle(el);
    const shadows = style.boxShadow.match(/rgba?\([^)]*\)/g) ?? [];
    return {
      border: style.borderTopColor,
      outline: style.outlineColor,
      outlineStyle: style.outlineStyle,
      outlineWidth: parseFloat(style.outlineWidth),
      halo: shadows[0] ?? null,
    };
  });
}

test.describe("the magnet's look", () => {
  test("an unrated player's disc shows the position in a dashed disc, and no rating is said on the court", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    // Sami Kowal is unrated. Sami Kowal is put on the floor in place of Dario, so the court shows that disc.
    await magnet(team, "Sami Kowal").click();
    await team.getByRole("button", { name: "Put Sami Kowal on the top, in place of Dario Velasquez" }).click();
    const sami = magnet(team, "Sami Kowal");
    await expect(sami).toHaveAccessibleName(/on the top/);
    await expect(sami.locator("[data-disc]")).toHaveText("G-F");
    await expect(sami.locator("[data-disc]")).toHaveCSS("border-top-style", "dashed");
    await expect(sami.getByText("no rating", { exact: true })).toBeVisible();
  });

  test("the court fills its column up to 760px, and its discs and letters follow its width", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const court = await team.locator("[data-court]").boundingBox();
    expect(court?.width, "court width").toBeGreaterThanOrEqual(759);
    expect(court?.width, "court width").toBeLessThanOrEqual(761);
    const disc = magnet(team, "Dario Velasquez").locator("[data-disc]");
    expect((await disc.boundingBox())?.width, "disc at 760px").toBeCloseTo(68, 0);
    await expect(disc).toHaveCSS("font-size", "34px");
  });

  test("the top place is at 318 of the drawing's 380, as approved, when its name has room below", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const floor = await team.locator("[data-court]").boundingBox();
    const disc = await discOf(team, "Dario Velasquez");
    if (floor === null) throw new Error("the court has no box");
    expect((disc.y - floor.y) / floor.height).toBeCloseTo(318 / 380, 2);
  });

  test("on a phone the top name stays on the court, and the top place moves up only as far as that needs", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const floor = await team.locator("[data-court]").boundingBox();
    if (floor === null) throw new Error("the court has no box");
    const disc = await discOf(team, "Dario Velasquez");
    const name = await magnet(team, "Dario Velasquez").locator("[data-tag]").boundingBox();
    if (name === null) throw new Error("the name has no box");
    expect(name.y + name.height, "4px free under the name").toBeLessThanOrEqual(floor.y + floor.height - 3.9);
    expect((disc.y - floor.y) / floor.height).toBeLessThanOrEqual(318 / 380 + 0.005);
  });

  test("on a phone the names that fit their place are whole: Velasquez, Ostrander, Ñúñez-Ruiz, B. Harlow, T. Harlow", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const empty = group(page, EMPTY);
    for (const [board, name] of [
      [team, "Dario Velasquez"],
      [team, "Pell Ostrander"],
      [team, "Mateo Ñúñez-Ruiz"],
      [empty, "Ben Harlow"],
      [empty, "Ty Harlow"],
    ] as const) {
      expect(await isCut(magnet(board, name).locator("[data-tag]")), name).toBe(false);
    }
  });

  test("on a phone an 18-letter name on the top place is whole", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const teamCase = section(page, TEAM);
    await teamCase.getByLabel("Player to add").selectOption({ label: "Shai Gilgeous-Alexander" });
    await teamCase.getByRole("button", { name: "Add to bench" }).click();
    // Tap the player to pick them up, then tap the top place, where Dario is: they go there.
    await magnet(team, "Shai Gilgeous-Alexander").click();
    await team.getByRole("button", { name: /^Put Shai Gilgeous-Alexander on the top/ }).click();
    await expect(magnet(team, "Shai Gilgeous-Alexander")).toHaveAccessibleName(/on the top/);
    expect(await isCut(magnet(team, "Shai Gilgeous-Alexander").locator("[data-tag]")), "Gilgeous-Alexander").toBe(false);
  });

  test("on a phone a court name is centred under its disc, or moved in to the court's edge where it would leave", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const floor = await team.locator("[data-court]").boundingBox();
    if (floor === null) throw new Error("the court has no box");
    const courtMagnets = team.locator("[data-court] [data-player]");
    const count = await courtMagnets.count();
    expect(count).toBe(5);
    for (let i = 0; i < count; i += 1) {
      const magnetHere = courtMagnets.nth(i);
      const disc = await magnetHere.locator("[data-disc]").boundingBox();
      const tag = await magnetHere.locator("[data-tag]").boundingBox();
      if (disc === null || tag === null) throw new Error("a magnet has no box");
      const offCentre = Math.abs(tag.x + tag.width / 2 - (disc.x + disc.width / 2));
      const atEdge =
        Math.abs(tag.x - floor.x) <= 1 || Math.abs(tag.x + tag.width - (floor.x + floor.width)) <= 1;
      expect(offCentre <= 1 || atEdge, `tag of magnet ${i} is off centre and not at the court edge`).toBe(true);
    }
  });

  test("a disc on a phone is 52px, as approved, and it is never under 40px", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const disc = magnet(team, "Dario Velasquez").locator("[data-disc]");
    expect((await disc.boundingBox())?.width, "disc at 390px").toBeCloseTo(52, 0);
  });

  test("a disc is never under 40px, and a name is never under 12px, on a phone", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const disc = magnet(team, "Dario Velasquez").locator("[data-disc]");
    expect((await disc.boundingBox())?.width ?? 0).toBeGreaterThanOrEqual(40);
    await expect(magnet(team, "Dario Velasquez").locator("[data-tag]")).toHaveCSS("font-size", /^(12|13)px$/);
  });

  test("a long name is shown in full on a 760px court and on a phone court, where the top place has the whole court", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 900 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    // Pietro Vandenberghe-Ruiz is on the bench. That player goes to the top, in place of Dario.
    await magnet(team, "Pietro Vandenberghe-Ruiz").click();
    await team.getByRole("button", { name: "Put Pietro Vandenberghe-Ruiz on the top, in place of Dario Velasquez" }).click();
    const tag = magnet(team, "Pietro Vandenberghe-Ruiz").locator("[data-tag]");
    await expect(tag).toHaveText("Vandenberghe-Ruiz");
    const fits = await tag.evaluate((el) => el.scrollWidth <= el.clientWidth);
    expect(fits, "the name fits the court").toBe(true);
    // Cut only where it would touch a neighbour or leave the court: on the top place it has room at 320px too.
    await page.setViewportSize({ width: 320, height: 900 });
    expect(await isCut(tag), "the name is whole on a phone court").toBe(false);
  });

  test("the court has 12px rounded corners, and 12px of space to the bench", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    // The drawn court is the drawing: its corners are the ones the eye sees.
    await expect(team.locator("[data-court] svg")).toHaveCSS("border-top-left-radius", "12px");
    const court = await team.locator("[data-court]").boundingBox();
    const bench = await team.locator("[data-tray]").boundingBox();
    expect((bench?.y ?? 0) - ((court?.y ?? 0) + (court?.height ?? 0))).toBeCloseTo(12, 0);
  });

  test("zone captions are hidden by default and shown with showLabel, on the two-team page", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    const caption = await team.getByText("Floor", { exact: true }).boundingBox();
    expect(caption?.width ?? 0, "the Floor caption is visually hidden").toBeLessThanOrEqual(1);
    const trade = group(page, TRADE);
    await expect(trade.getByText("Home", { exact: true })).toBeVisible();
    await expect(trade.getByText("Boston", { exact: true })).toBeVisible();
  });

  test("a focus ring shows on the key, on maple and on the card, in both modes", async ({ page }) => {
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(PAGE);
      const empty = group(page, EMPTY);
      await tabTo(page, "Dario Velasquez,", EMPTY);
      const ring = await edgeOf(magnet(empty, "Dario Velasquez").locator("[data-disc]"));
      expect(ring.outlineStyle, scheme).toBe("solid");
      for (const background of ["var(--accent)", "var(--wood)", "var(--card)"]) {
        const drawn = await drawnColour(page, background);
        const best = Math.max(contrast(ring.outline, drawn), contrast(ring.halo ?? ring.outline, drawn));
        expect(best, `${scheme}: ring against ${background}`).toBeGreaterThanOrEqual(3);
      }
      expect(ring.outline, "the ring is not the key green").not.toBe(await drawnColour(page, "var(--accent)"));
    }
  });

  test("a picked magnet has a real outline, so it survives forced colours", async ({ page }) => {
    await page.emulateMedia({ forcedColors: "active" });
    await page.goto(PAGE);
    const empty = group(page, EMPTY);
    await magnet(empty, "Ben Harlow").click();
    const ring = await edgeOf(magnet(empty, "Ben Harlow").locator("[data-disc]"));
    expect(ring.outlineStyle).toBe("solid");
    expect(ring.outlineWidth).toBeGreaterThanOrEqual(2);
  });

  test("empty rings and the dashed edge of an unrated disc reach 3:1 on what they stand on", async ({ page }) => {
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(PAGE);
      const empty = group(page, EMPTY);
      const ringEdge = await edgeOf(empty.getByRole("button", { name: "Right corner, empty" }));
      const maple = await drawnColour(page, "var(--wood)");
      const key = await drawnColour(page, "var(--accent)");
      expect(contrast(ringEdge.border, maple), `${scheme}: empty ring on maple`).toBeGreaterThanOrEqual(3);
      expect(contrast(ringEdge.border, key), `${scheme}: empty ring on the key`).toBeGreaterThanOrEqual(3);

      const team = group(page, TEAM);
      const well = await drawnColour(page, "var(--well)");
      const benched = await edgeOf(magnet(team, "Sami Kowal").locator("[data-disc]"));
      expect(contrast(benched.border, well), `${scheme}: unrated dashed edge on the bench`).toBeGreaterThanOrEqual(3);

      await magnet(team, "Sami Kowal").click();
      await team.getByRole("button", { name: "Put Sami Kowal on the top, in place of Dario Velasquez" }).click();
      const sami = await edgeOf(magnet(team, "Sami Kowal").locator("[data-disc]"));
      expect(contrast(sami.border, maple), `${scheme}: unrated dashed edge on maple`).toBeGreaterThanOrEqual(3);
      expect(contrast(sami.border, key), `${scheme}: unrated dashed edge on the key`).toBeGreaterThanOrEqual(3);
    }
  });

  test("every empty ring is a 44px target, small boards included", async ({ page }) => {
    for (const width of [320, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      for (const [name, empty] of [
        [EMPTY, "Right corner, empty"],
        [TRADE, "Boston, right corner, empty"],
      ] as const) {
        const box = await group(page, name).getByRole("button", { name: empty }).boundingBox();
        expect(box?.width ?? 0, `${empty} at ${width}px`).toBeGreaterThanOrEqual(44);
        expect(box?.height ?? 0, `${empty} at ${width}px`).toBeGreaterThanOrEqual(44);
      }
    }
  });

  test("the bench's end slot stands level with the discs", async ({ page }) => {
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await magnet(team, "Ilse Brannock").click();
    const slot = await team.getByRole("button", { name: "Put Ilse Brannock at the end of the bench" }).boundingBox();
    const disc = await team.locator('[data-player="130"] [data-disc]').boundingBox();
    expect(Math.abs((slot?.y ?? 0) - (disc?.y ?? 0))).toBeLessThanOrEqual(1);
  });

  test("a magnet lifted from the bench keeps the dark name tag, and the name under a drop ring is hidden", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const court = await magnet(board, "Dario Velasquez").locator("[data-tag]").evaluate((el) => getComputedStyle(el).backgroundColor);
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 10, { steps: 4 });
    const lifted = await page.locator("[data-drag-layer] [data-tag]").evaluate((el) => getComputedStyle(el).backgroundColor);
    expect(lifted, "the lifted name is on the dark tag").toBe(court);
    const taken = centre(await magnet(board, "Dario Velasquez").locator("[data-disc]").boundingBox());
    await page.mouse.move(taken.x, taken.y, { steps: 6 });
    await expect(magnet(board, "Dario Velasquez").locator("[data-tag]")).toHaveCSS("visibility", "hidden");
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez").locator("[data-tag]")).toHaveCSS("visibility", "visible");
  });

  for (const width of [390, 1360]) {
    test(`at ${width}px a magnet in the air has the disc and the name it had where it was lifted`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      for (const [board, name] of [
        [group(page, NAMES), "Shai Gilgeous-Alexander"],
        [group(page, EMPTY), "Ben Harlow"],
      ] as const) {
        await board.scrollIntoViewIfNeeded();
        const read = (scope: Locator) =>
          scope.evaluate((el) => {
            const disc = el.querySelector("[data-disc]")?.getBoundingClientRect();
            const tag = el.querySelector("[data-tag]");
            if (disc === undefined || tag === null) throw new Error("a magnet has no disc or no name");
            const box = tag.getBoundingClientRect();
            const style = getComputedStyle(tag);
            return {
              disc: disc.width,
              font: style.fontSize,
              line: style.lineHeight,
              below: Math.round(box.top - disc.bottom),
              words: Math.round(box.width - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)),
            };
          });
        const before = await read(magnet(board, name));
        const start = await discOf(board, name);
        await page.mouse.move(start.x, start.y);
        await page.mouse.down();
        await page.mouse.move(start.x + 30, start.y - 10, { steps: 4 });
        expect(await read(page.locator("[data-drag-layer]")), name).toEqual(before);
        await page.keyboard.press("Escape");
        await page.mouse.up();
      }
    });
  }

  test("a drop ring is a circle around the disc alone", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, EMPTY);
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Ben Harlow").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 30, start.y + 10, { steps: 4 });
    const taken = centre(await magnet(board, "Dario Velasquez").locator("[data-disc]").boundingBox());
    await page.mouse.move(taken.x, taken.y, { steps: 6 });
    const disc = await board.locator("[data-over] [data-disc]").boundingBox();
    expect(disc?.width ?? 0).toBeCloseTo(disc?.height ?? -1, 0);
    const ring = await edgeOf(board.locator("[data-over] [data-disc]"));
    expect(ring.outlineStyle).toBe("solid");
    await page.mouse.up();
  });
});

test.describe("touch and the context menu", () => {
  test("the context menu is refused while a press is under way, and allowed when there is none", async ({ page }) => {
    await page.goto(PAGE);
    const dario = magnet(group(page, EMPTY), "Dario Velasquez");
    await dario.scrollIntoViewIfNeeded();
    const menu = (): Promise<boolean> =>
      dario.evaluate((el) => {
        const event = new MouseEvent("contextmenu", { bubbles: true, cancelable: true });
        el.dispatchEvent(event);
        return event.defaultPrevented;
      });
    expect(await menu(), "no press").toBe(false);
    const box = centre(await dario.boundingBox());
    await page.mouse.move(box.x, box.y);
    await page.mouse.down();
    expect(await menu(), "during a press").toBe(true);
    await page.mouse.up();
  });
});

test.describe("where a magnet will land on a bench", () => {
  test("an empty bench shows the ring where the magnet will land", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, "Empty bench");
    await board.scrollIntoViewIfNeeded();
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    const tray = centre(await board.locator("[data-tray='bench']").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 3, start.y);
    await expect(board.locator("[data-end] [data-disc]")).toHaveCSS("outline-style", "none");
    await page.mouse.move(tray.x, tray.y, { steps: 14 });
    await expect(board.locator("[data-end] [data-disc]")).toHaveCSS("outline-style", "solid");
    await expect(board.locator("[data-end] [data-disc]"), "the end place is shown in a drag").toHaveCSS("visibility", "visible");
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the bench/);
  });
});

test.describe("the end of a full bench that is scrolled", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("the end place shows its ring, and a drop there lands last", async ({ page }) => {
    await page.goto(PAGE);
    const board = group(page, "Full bench");
    await board.scrollIntoViewIfNeeded();
    const tray = board.locator("[data-tray='bench']");
    await tray.evaluate((el) => {
      el.scrollLeft = el.scrollWidth;
    });
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    // The end place sits just after the last player, to the right: a point on its disc, not past it.
    const last = (await board.getByRole("list", { name: "Bench" }).locator("[data-player]").last().boundingBox()) ?? null;
    if (last === null) throw new Error("the last bench player has no box");
    const end = { x: last.x + last.width + 30, y: last.y + last.height / 2 };
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 3, start.y);
    await page.mouse.move(end.x, end.y, { steps: 14 });
    await expect(board.locator("[data-end] [data-disc]")).toHaveCSS("outline-style", "solid");
    await expect(board.locator("[data-end] [data-disc]"), "the end place is shown in a drag").toHaveCSS("visibility", "visible");
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the bench/);
    expect((await benchOrder(board)).at(-1)).toBe("Velasquez");
  });
});

test.describe("a magnet lifted inside a dialog", () => {
  test("is drawn last, above the dialog, and stays fixed under the pointer", async ({ page }) => {
    await page.goto(PAGE);
    await page.getByRole("button", { name: "Open the board in a dialog" }).click();
    const dialog = page.getByRole("dialog", { name: "Lineup" });
    await expect(dialog).toBeVisible();
    const board = dialog.getByRole("group", { name: "Board in a dialog", exact: true });
    const start = centre(await magnet(board, "Dario Velasquez").boundingBox());
    const bench = centre(await board.locator("[data-tray='bench']").boundingBox());
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(start.x + 3, start.y);
    await page.mouse.move(bench.x, bench.y, { steps: 14 });
    const state = await lifted(page);
    expect(state, "a magnet is in the air").not.toBeNull();
    expect(state?.onTop, "drawn last in the page, above the dialog").toBe(true);
    expect(state?.fixed, "fixed to the page").toBe(true);
    // Drawn last is not enough on its own: the magnet must also out-stack the dialog's own layer.
    const stack = await page.evaluate(() => {
      const dialogEl = document.querySelector<HTMLElement>("[role='dialog']");
      let overlay: HTMLElement | null = dialogEl;
      while (overlay !== null && getComputedStyle(overlay).position !== "fixed") overlay = overlay.parentElement;
      const layer = document.querySelector<HTMLElement>("[data-drag-layer]");
      return {
        layer: Number(layer === null ? NaN : getComputedStyle(layer).zIndex),
        overlay: Number(overlay === null ? NaN : getComputedStyle(overlay).zIndex),
      };
    });
    expect(stack.layer, "the magnet's z-index is above the dialog's overlay").toBeGreaterThan(stack.overlay);
    await page.mouse.up();
    await expect(page.locator("[data-drag-layer]")).toHaveCount(0);
  });
});

test.describe("the names on a tray that does not scroll", () => {
  test("a name takes the free space of the trade lane, whole, and its disc stays centred over it", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 1000 });
    await page.goto(PAGE);
    const lane = group(page, TRADE).locator("[data-tray='lane']");
    const shai = magnet(lane, "Shai Gilgeous-Alexander");
    await expect(shai.locator("[data-tag]")).toHaveText("Gilgeous-Alexander");
    expect(await isCut(shai.locator("[data-tag]")), "the name is whole").toBe(false);
    const tag = await shai.locator("[data-tag]").boundingBox();
    const disc = await shai.locator("[data-disc]").boundingBox();
    if (tag === null || disc === null) throw new Error("no box");
    expect(Math.abs(centre(tag).x - centre(disc).x), "disc centred over its name").toBeLessThanOrEqual(1);
    const other = await magnet(lane, "Owen Pike").boundingBox();
    const shaiBox = await shai.boundingBox();
    if (other === null || shaiBox === null) throw new Error("no box");
    const apart = shaiBox.x >= other.x + other.width || other.x >= shaiBox.x + shaiBox.width;
    expect(apart, "the names do not overlap").toBe(true);
  });
});

/** Lets a resize, a scroll or a focus move reach the page before it is read. */
async function settle(page: Page): Promise<void> {
  await page.evaluate(
    () => new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => done()))),
  );
}

/** The button beside the full bench. It is only in the page while the bench scrolls. */
function moreButton(full: Locator): Locator {
  return full.getByRole("button", { name: "Show more players on Bench" });
}

/** The width one press scrolls: the visible width less one disc. */
async function pageStep(bench: Locator): Promise<number> {
  return bench.evaluate((el) => {
    const disc = el.querySelector<HTMLElement>("[data-player] [data-disc]");
    if (disc === null) throw new Error("no disc");
    return el.clientWidth - disc.offsetWidth;
  });
}

/**
 * True when the bench's players and its landing place reach past its visible width plus `extra`,
 * measured from the items and the bench's own padding, not from the scroll. `extra` is the gutter's
 * width when it is shown. The landing place always has its room, so it counts.
 */
async function benchScrolls(bench: Locator, extra = 0): Promise<boolean> {
  return bench.evaluate(
    (el, more) => {
      const end = Math.max(
        0,
        ...[...el.querySelectorAll<HTMLElement>(":scope > li")].map((li) => li.offsetLeft + li.offsetWidth),
      );
      return end + parseFloat(getComputedStyle(el).paddingRight) > el.clientWidth + more;
    },
    extra,
  );
}

/** True when the button's box covers a player's magnet, its name included. */
async function overlapsPlayer(button: Locator): Promise<boolean> {
  return button.evaluate((el) => {
    const r = el.getBoundingClientRect();
    const list = el.parentElement?.querySelector("[data-tray='bench']")?.getBoundingClientRect();
    if (list === undefined) throw new Error("no list");
    // A player scrolled out of the list lies under the button in the DOM but is not drawn there.
    return [...document.querySelectorAll("[data-tray='bench'] [data-player]")].some((p) => {
      const q = p.getBoundingClientRect();
      const right = Math.min(q.right, list.right);
      return q.left < r.right && right > r.left && q.top < r.bottom && q.bottom > r.top;
    });
  });
}

test.describe("a tray that scrolls has a button beside its players", () => {
  test("the button sits in a gutter beside the discs: 44 px square, a quiet glyph, no fill or shadow, a focus ring", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    await full.scrollIntoViewIfNeeded();
    const button = moreButton(full);
    await expect(button).toBeVisible();
    // The same chevron as the top nav's edge, drawn as an svg, not a text character.
    await expect(button.locator("svg path")).toHaveAttribute("d", "M4 2l4 4-4 4");
    const box = await button.boundingBox();
    const list = await full.locator("[data-tray='bench']").boundingBox();
    if (box === null || list === null) throw new Error("no box");
    expect(box.width, "44 px wide").toBe(44);
    expect(box.height, "44 px high").toBe(44);
    expect(box.x, "beside the list, not over it").toBeGreaterThanOrEqual(list.x + list.width - 1);
    expect(await overlapsPlayer(button), "over no player").toBe(false);
    const look = await button.evaluate((el) => {
      const s = getComputedStyle(el);
      return { fill: s.backgroundColor, shadow: s.boxShadow };
    });
    expect(look.fill, "no fill").toMatch(/^(rgba\(0, 0, 0, 0\)|transparent)$/);
    expect(look.shadow, "no shadow").toBe("none");
    await button.focus();
    const ring = await button.evaluate((el) => ({
      focused: el.matches(":focus-visible"),
      style: getComputedStyle(el).outlineStyle,
      width: parseFloat(getComputedStyle(el).outlineWidth),
    }));
    expect(ring.focused, "focus shows").toBe(true);
    expect(ring.style, "a visible ring").not.toBe("none");
    expect(ring.width, "a ring at least 2 px").toBeGreaterThanOrEqual(2);
  });

  test("a press scrolls the bench by its visible width less one disc, and leaves a player's focus alone", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    await full.scrollIntoViewIfNeeded();
    const bench = full.locator("[data-tray='bench']");
    const step = await pageStep(bench);
    const player = bench.locator("[data-player]").first();
    await player.focus();
    const start = await bench.evaluate((el) => el.scrollLeft);
    await moreButton(full).click();
    await expect.poll(() => bench.evaluate((el, s) => el.scrollLeft - s, start)).toBeGreaterThanOrEqual(step - 2);
    expect(await bench.evaluate((el, s) => el.scrollLeft - s, start), "one step, not more").toBeLessThanOrEqual(step + 2);
    await expect(player, "focus stays on the player").toBeFocused();
  });

  test("Tab from the first bench player passes every player and never stops on the button", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    await full.scrollIntoViewIfNeeded();
    const bench = full.locator("[data-tray='bench']");
    const count = await bench.locator("[data-player]").count();
    await expect(moreButton(full), "the button is shown while the bench scrolls").toBeVisible();
    await expect(moreButton(full), "not a stop in the tab order").toHaveAttribute("tabindex", "-1");
    await bench.locator("[data-player]").first().focus();
    const stops: string[] = [];
    for (let i = 0; i < count; i += 1) {
      await page.keyboard.press("Tab");
      stops.push(
        await page.evaluate(() => {
          const el = document.activeElement;
          if (el?.hasAttribute("data-more")) return "button";
          return el?.hasAttribute("data-player") ? "player" : "other";
        }),
      );
    }
    // The players after the first, then the bench's end place: the button is never one of the stops.
    expect(stops, "each Tab moves to the next player, never to the button").toEqual([
      ...Array(count - 1).fill("player"),
      "other",
    ]);
  });

  test("with reduced motion the press jumps by the same step, with no animation", async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    await full.scrollIntoViewIfNeeded();
    const bench = full.locator("[data-tray='bench']");
    const step = await pageStep(bench);
    const start = await bench.evaluate((el) => el.scrollLeft);
    await moreButton(full).click();
    expect(await bench.evaluate((el, s) => el.scrollLeft - s, start), "already moved").toBeGreaterThanOrEqual(step - 2);
  });

  test("at the end the button is hidden and keeps its gutter", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    await full.scrollIntoViewIfNeeded();
    const bench = full.locator("[data-tray='bench']");
    const button = moreButton(full);
    const before = await button.boundingBox();
    await bench.evaluate((el) => {
      el.scrollLeft = el.scrollWidth;
    });
    await expect(button, "hidden at the end").toBeHidden();
    // Hidden by visibility, so it is still in the DOM (the role locator skips it) and keeps its box.
    await expect(full.locator("[data-more]")).toHaveCSS("visibility", "hidden");
    expect(await full.locator("[data-more]").boundingBox(), "the gutter stays where it was").toEqual(before);
    await bench.evaluate((el) => {
      el.scrollLeft = 0;
    });
    await expect(button, "back after scrolling back").toBeVisible();
  });

  test("the button is there at every width where the bench scrolls, and never flips at another width", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    const bench = full.locator("[data-tray='bench']");
    const shown: boolean[] = [];
    for (let width = 320; width <= 1400; width += 20) {
      await page.setViewportSize({ width, height: 900 });
      await settle(page);
      const hasButton = (await moreButton(full).count()) > 0;
      expect(hasButton, `the button at ${width} px only where the bench scrolls`).toBe(
        await benchScrolls(bench, hasButton ? 44 : 0),
      );
      shown.push(hasButton);
    }
    const changes = shown.slice(1).filter((on, i) => on !== shown[i]).length;
    expect(changes, "the button changes at most once from 320 to 1400 px").toBeLessThanOrEqual(1);
  });
});

/** What a reader sees of every tray on the page: its state, box, each disc's x and each name. */
interface TrayView {
  layout: string[];
  boxes: string[];
  discs: string[];
  names: string[];
}

async function trayView(page: Page): Promise<TrayView> {
  return page.evaluate(() => {
    const trays = [...document.querySelectorAll<HTMLElement>("[data-tray]")];
    return {
      layout: trays.map((t) => t.dataset.layout ?? ""),
      boxes: trays.map((t) => {
        const r = t.getBoundingClientRect();
        // The top is in page coordinates: a drag may scroll the page to reach the board.
        return [r.left, r.top + window.scrollY, r.width, r.height].map((v) => v.toFixed(1)).join(",");
      }),
      discs: trays.flatMap((t) =>
        [...t.querySelectorAll<HTMLElement>("[data-player] [data-disc]")].map((d) => d.getBoundingClientRect().left.toFixed(1)),
      ),
      names: trays.flatMap((t) => [...t.querySelectorAll<HTMLElement>("[data-tag]")].map((n) => n.textContent ?? "")),
    };
  });
}

/** A plain or cut tray is never scrolled sideways: its content fits its visible width. */
async function plainTraysFit(page: Page): Promise<boolean> {
  return page.evaluate(() =>
    [...document.querySelectorAll<HTMLElement>("[data-tray]")]
      .filter((t) => t.dataset.layout !== "scroll")
      .every((t) => t.scrollWidth <= t.clientWidth),
  );
}

/** Starts a drag from the first disc of a board, looks, presses Escape and looks again. */
async function dragAndEscape(page: Page, scope: Locator): Promise<{ during: TrayView; after: TrayView }> {
  await scope.scrollIntoViewIfNeeded();
  const start = centre(await scope.locator("[data-player] [data-disc]").first().boundingBox());
  await page.mouse.move(start.x, start.y);
  await page.mouse.down();
  await page.mouse.move(start.x + 3, start.y);
  await page.mouse.move(start.x + 30, start.y + 5, { steps: 4 });
  await settle(page);
  await expect(scope.locator("[data-end] [data-disc]").first(), "a drag is under way").toHaveCSS("visibility", "visible");
  const during = await trayView(page);
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await settle(page);
  return { during, after: await trayView(page) };
}

test.describe("the state of a bench is set by widths alone", () => {
  const TEAM_PAGE = "/parts/team/";

  test("before a pick, during a drag and after Escape the lists, discs and names are the same, at every width", async ({
    page,
  }) => {
    for (const width of [320, 328, 390, 768, 920, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      await settle(page);
      const before = await trayView(page);
      const { during, after } = await dragAndEscape(page, group(page, TEAM));
      expect(during, `during a drag at ${width} px`).toEqual(before);
      expect(after, `after Escape at ${width} px`).toEqual(before);
      expect(await plainTraysFit(page), `no sideways scroll in plain or cut at ${width} px`).toBe(true);
    }
  });

  test("on the team page the bench keeps the same view as the roster is removed one by one", async ({
    page,
  }) => {
    // Twenty removals at six widths, each with a drag: longer than the default 30 seconds.
    test.setTimeout(300_000);
    for (const width of [320, 328, 390, 768, 920, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(`${TEAM_PAGE}?case=roster20`);
      await expect(page.getByText("Projected net rating, points per 100 possessions")).toBeVisible();
      const bench = page.locator("[data-tray='bench']");
      let left = 20;
      while (left > 0) {
        if ((await bench.locator("[data-player]").count()) > 0) {
          const before = await trayView(page);
          const { during, after } = await dragAndEscape(page, bench);
          expect(during, `during a drag with ${left} on the team, at ${width} px`).toEqual(before);
          expect(after, `after Escape with ${left} on the team, at ${width} px`).toEqual(before);
        }
        expect(await plainTraysFit(page), `no sideways scroll with ${left} on the team at ${width} px`).toBe(true);
        // The minutes list covers the board while it is open, so it is opened for each removal only.
        await page.getByRole("button", { name: "Change minutes" }).click();
        const roster = page.getByRole("list", { name: "Players on the team" }).getByRole("listitem");
        await expect(roster, "the roster to remove from").toHaveCount(left);
        await page.getByRole("list", { name: "Players on the team" }).getByRole("button", { name: /^Remove / }).first().click();
        left -= 1;
        await expect(roster, `one player fewer at ${width} px`).toHaveCount(left);
        await page.getByRole("button", { name: "Done" }).click();
      }
    }
  });

  test("as the full bench widens from 320 to 1400 px its state goes scroll, then cut, then plain, and never back", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    const bench = full.locator("[data-tray='bench']");
    // One long name, so the names are cut at the narrow widths.
    await bench.locator("[data-tag]").first().evaluate((el) => {
      el.textContent = "Thaddeus Montgomery-Okonkwo-Lindqvist III";
    });
    const states: string[] = [];
    for (let width = 320; width <= 1400; width += 4) {
      await page.setViewportSize({ width, height: 900 });
      await settle(page);
      states.push(await bench.getAttribute("data-layout") ?? "");
    }
    expect(states[0], "the narrowest bench scrolls").toBe("scroll");
    expect(states.at(-1), "the widest bench is plain").toBe("plain");
    const changes = states.filter((s, i) => i === 0 || s !== states[i - 1]);
    expect(changes, "the states in order, each once").toEqual(["scroll", "cut", "plain"]);
  });
});

/** A point in the gutter of a bench's well, level with its last disc: past the end of the list. */
async function gutterPoint(bench: Locator): Promise<{ x: number; y: number }> {
  const well = await bench.locator("xpath=..").boundingBox();
  const disc = await bench.locator("[data-player] [data-disc]").last().boundingBox();
  if (well === null || disc === null) throw new Error("the bench has no box");
  return { x: well.x + well.width - 22, y: disc.y + disc.height / 2 };
}

test.describe("a magnet let go over the gutter lands on the bench", () => {
  for (const width of [320, 390, 1360]) {
    test(`at ${width} px a bench player let go in the gutter lands last, and so does a floor magnet`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      const full = group(page, "Full bench");
      const bench = full.locator("[data-tray='bench']");
      await full.scrollIntoViewIfNeeded();
      await bench.evaluate((el) => {
        el.scrollLeft = el.scrollWidth;
      });
      const before = await benchOrder(full);
      const k = before.length - 2;
      await dragWithMouse(page, full, bench.locator("[data-player]").nth(k), await gutterPoint(bench));
      expect(await benchOrder(full)).toEqual([...before.slice(0, k), ...before.slice(k + 1), before[k]]);

      const team = group(page, TEAM);
      const teamBench = team.locator("[data-tray='bench']");
      await team.scrollIntoViewIfNeeded();
      const floor = team.locator("[data-court] [data-player]").first();
      // The magnet's first text is its label, which starts with the name.
      const floorName = ((await floor.textContent()) ?? "").split(",")[0] ?? "";
      await teamBench.evaluate((el) => {
        el.scrollLeft = el.scrollWidth;
      });
      await dragWithMouse(page, team, floor, await gutterPoint(teamBench));
      await expect(teamBench.locator("[data-player]").last()).toHaveAccessibleName(
        new RegExp(`^${escapeRe(floorName)},`),
      );
    });
  }

  test("at 390 px a finger let go in the gutter lands the bench player last", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    const bench = full.locator("[data-tray='bench']");
    await full.scrollIntoViewIfNeeded();
    await bench.evaluate((el) => {
      el.scrollLeft = el.scrollWidth;
    });
    const before = await benchOrder(full);
    const k = before.length - 2;
    const from = centre(await bench.locator("[data-player]").nth(k).boundingBox());
    await holdAndDrag(page, from, [{ x: from.x + 20, y: from.y }, await gutterPoint(bench)]);
    expect(await benchOrder(full)).toEqual([...before.slice(0, k), ...before.slice(k + 1), before[k]]);
  });
});

test.describe("dropping still works with the button there", () => {
  test("a magnet dropped on the bench's end place joins the end, with the button in place", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 900 });
    await page.goto(PAGE);
    const full = group(page, "Full bench");
    await full.scrollIntoViewIfNeeded();
    const bench = full.locator("[data-tray='bench']");
    await bench.evaluate((el) => {
      el.scrollLeft = el.scrollWidth;
    });
    await expect(moreButton(full)).toBeHidden();
    const before = await benchOrder(full);
    const k = before.length - 2;
    await dragWithMouse(page, full, bench.locator("[data-player]").nth(k), bench.locator("[data-end] button"));
    expect(await benchOrder(full)).toEqual([...before.slice(0, k), ...before.slice(k + 1), before[k]]);
  });
});

/** How much larger than its set size the body text is drawn. */
async function drawnScale(page: Page): Promise<number> {
  return page.evaluate(() => {
    const probe = document.createElement("div");
    probe.style.width = "100px";
    document.body.append(probe);
    const drawn = probe.getBoundingClientRect().width;
    probe.remove();
    return drawn / 100;
  });
}

test.describe("the page at 200 percent zoom", () => {
  // Sizes are in px, so a bigger browser font changes nothing: zoom is how a reader doubles the text.
  // 640 px at 200 percent leaves 320 px of layout, the narrowest the site supports.
  for (const width of [640, 1360]) {
    test(`at ${width} px nothing overlaps, the page does not scroll sideways, and a name is cut only while the bench cuts or scrolls`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      await page.addStyleTag({ content: "html { zoom: 2; }" });
      expect(await drawnScale(page), "the zoom took effect").toBeGreaterThan(1.9);
      await settle(page);
      const full = group(page, "Full bench");
      await full.scrollIntoViewIfNeeded();
      const bench = full.locator("[data-tray='bench']");
      const pageFits = await page.evaluate(
        () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
      );
      expect(pageFits, "no sideways page scroll").toBe(true);
      const scrolls = await benchScrolls(bench);
      const button = moreButton(full);
      if ((await button.count()) > 0) {
        expect(await overlapsPlayer(button), "the button covers no player").toBe(false);
      }
      const discsCut = await bench.evaluate((el) => {
        const list = el.getBoundingClientRect();
        return [...el.querySelectorAll<HTMLElement>("[data-player] [data-disc]")].some((d) => {
          const r = d.getBoundingClientRect();
          return r.left < list.left - 1 || r.right > list.right + 1;
        });
      });
      expect(discsCut && !scrolls, "no disc cut by the edge of a bench that fits").toBe(false);
      const namesCut = await bench.evaluate((el) =>
        [...el.querySelectorAll<HTMLElement>("[data-tag]")].some((t) => t.scrollWidth > t.clientWidth),
      );
      const cutOrScrolls = (await bench.getAttribute("data-layout")) !== "plain";
      expect(namesCut && !cutOrScrolls, "a name is cut only while the bench cuts or scrolls").toBe(false);
    });
  }
});
