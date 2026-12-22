import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Locator, type Page } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

const PAGE = "/parts/board/";
const TEAM = "Team builder board";
const EMPTY = "Board with empty spots";
const TRADE = "Trade lab";
const SWAP = "Player swap";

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
    await expect(team.getByRole("status")).toHaveText("Undid: Ty Harlow and Pell Ostrander changed places.");
    await expect(undo).toBeFocused();

    await undo.click();
    await expect(magnet(team, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
    await expect(magnet(team, "Pell Ostrander")).toHaveAccessibleName(/on the right wing/);
    await expect(team.getByRole("status")).toHaveText("Undid: Dario Velasquez and Pell Ostrander changed places.");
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
  test("long names are cut with an ellipsis, the full name is the accessible name and no title repeats it", async ({
    page,
  }) => {
    await page.goto(PAGE);
    const long = magnet(group(page, TEAM), "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    await expect(long).not.toHaveAttribute("title");
    await expect(long.getByText(/^Montgomery-Okon…$/)).toBeAttached();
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
    // From the bench, a finger's vertical move cannot scroll the page (the tray pans sideways only).
    const from = centre(await magnet(board, "Ben Harlow").boundingBox());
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
    const start = centre(await magnet(team, "Sami Kowal").boundingBox());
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

  test("a drop counts by the disc's centre, not the pointer", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 1000 });
    await page.goto(PAGE);
    const team = group(page, TEAM);
    await team.scrollIntoViewIfNeeded();
    const thaddeus = magnet(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    const tag = await thaddeus.getByText(/^Montgomery-Okon…$/).boundingBox();
    if (tag === null) throw new Error("the tag has no box");
    const grab = { x: tag.x + tag.width - 3, y: tag.y + tag.height / 2 };
    const disc = await discOf(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III");
    const pell = await discOf(team, "Pell Ostrander");
    const offset = { x: grab.x - disc.x, y: grab.y - disc.y };

    // The pointer is on Pell, but the disc is about 60px away from his: nothing happens.
    await page.mouse.move(grab.x, grab.y);
    await page.mouse.down();
    await page.mouse.move(grab.x + 12, grab.y, { steps: 2 });
    await page.mouse.move(pell.x, pell.y, { steps: 8 });
    await page.mouse.up();
    await expect(magnet(team, "Thaddeus Montgomery-Okonkwo-Lindqvist III")).toHaveAccessibleName(/on the bench/);
    await expect(magnet(team, "Pell Ostrander")).toHaveAccessibleName(/on the right wing/);

    // The pointer is about 60px from Pell, but the disc is on him: they change places.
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
    await page.mouse.up();
    await expect(magnet(board, "Dario Velasquez")).toHaveAccessibleName(/on the right corner/);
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
    await expect(swap.getByRole("status")).toHaveText("Ben Harlow is resting, so nobody changes places with him.");
    await expect(magnet(swap, "Dario Velasquez")).toHaveAccessibleName(/on the top/);
  });
});

test.describe("layout", () => {
  for (const width of [320, 390, 768, 1360]) {
    test(`at ${width}px nothing overlaps, and the page does not scroll sideways`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(PAGE);
      await expectNoSidewaysScroll(page);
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
