import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import AxeBuilder from "@axe-core/playwright";
import { type Locator, type Page, expect, test } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

// The Era machine, System fit and How it was tested pages. The /parts/ routes show sample numbers;
// the real routes read the fixture files through a route, and must show no figure.

const ERAS = "/parts/eras/";
const FIT = "/parts/fit/";
const TESTED = "/parts/tested/";
const TESTED_REAL = "/tested/";
const DATA_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));
const WIDTHS = [320, 390, 768, 1024, 1360, 1920] as const;

/** Serves the fixture data files for the real routes, as the site serves its own /data/ folder. */
async function serveFixtures(page: Page): Promise<void> {
  await page.route("**/data/**", async (route) => {
    const relative = new URL(route.request().url()).pathname.replace(/^.*\/data\//, "");
    const file = `${DATA_DIR}${relative}`;
    if (!existsSync(file)) {
      await route.fulfill({ status: 404, body: "" });
      return;
    }
    const type = relative.endsWith(".bin") ? "application/octet-stream" : "application/json";
    await route.fulfill({ status: 200, contentType: type, body: readFileSync(file) });
  });
}

/** Presses Tab from where the focus is until the locator holds it, as a keyboard user would. */
async function tabTo(page: Page, target: Locator): Promise<void> {
  for (let presses = 0; presses < 60; presses += 1) {
    if (await target.evaluate((el) => el.contains(document.activeElement))) return;
    await page.keyboard.press("Tab");
  }
  throw new Error("Tab did not reach the control in 60 presses");
}

async function chooseDarioAndTeam(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Dario");
  await page.getByRole("option", { name: "Dario Velasquez" }).click();
  await page.getByRole("button", { name: /^Team/ }).click();
  await page.getByRole("option").first().click();
}

async function chooseMarlo(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Marlo");
  await page.getByRole("option", { name: "Marlo Quill" }).click();
}

test("the first visit asks for a player and two seasons", async ({ page }) => {
  await page.goto(ERAS);
  await expect(page.getByRole("heading", { level: 1, name: "Move a player to another season" })).toBeVisible();
  await expect(page.getByText("Choose a player and two seasons.").first()).toBeVisible();
  await expect(page.getByText("Sample numbers, made up to test the look.")).toBeVisible();
});

test("choosing a player fills in the latest season and shows the table", async ({ page }) => {
  await page.goto(ERAS);
  await chooseMarlo(page);
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 1995-96" })).toBeVisible();
  const result = page.getByRole("region", { name: "Era result" });
  await expect(result.getByRole("table")).toBeVisible();
  await expect(result.getByRole("columnheader", { name: "Then" })).toBeVisible();
  await expect(result.getByRole("rowheader", { name: "Points" })).toBeVisible();
  await expect(result.getByText("Moved is the same season in another league.")).toBeVisible();
});

test("the season strip moves the target with the arrow keys, as one tab stop", async ({ page }) => {
  await page.goto(ERAS);
  await chooseMarlo(page);
  const strip = page.getByRole("listbox", { name: "Season to move to" });
  // The newest season is the one played, so the target starts at the oldest.
  await expect(strip.getByRole("option", { name: "1995-96, played, move to" })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await tabTo(page, strip);
  await page.keyboard.press("ArrowRight");
  await expect(strip.getByRole("option", { name: "2010-11, played, move to" })).toHaveAttribute(
    "aria-selected",
    "true",
  );
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 2010-11" })).toBeVisible();
});

test("a broken link opens with what is valid and says what was dropped", async ({ page }) => {
  await page.goto(`${ERAS}?p=1001&from=1999-00`);
  await expect(page.getByRole("region", { name: "Left out of the shared link" })).toBeVisible();
  await expect(page.getByText("The season played is not in the data")).toBeVisible();
});

const PAGES = [
  { name: "the era page", path: ERAS, ready: chooseMarlo },
  { name: "the system fit page", path: FIT, ready: chooseDarioAndTeam },
  { name: "the testing page", path: TESTED, ready: async () => undefined },
] as const;

for (const target of PAGES) {
  test(`${target.name} has no sideways scroll at any width`, async ({ page }) => {
    await page.goto(target.path);
    await target.ready(page);
    for (const width of WIDTHS) {
      await page.setViewportSize({ width, height: 800 });
      // The strip measures its width after the resize (ResizeObserver), so the check waits for that.
      await expect
        .poll(() => page.evaluate(() => document.body.scrollWidth <= window.innerWidth))
        .toBe(true);
      await expectNoSidewaysScroll(page);
    }
  });

  for (const colorScheme of ["light", "dark"] as const) {
    for (const width of [390, 1360] as const) {
      test(`${target.name} has no axe violations at ${width}px, ${colorScheme}`, async ({ page }) => {
        await page.emulateMedia({ colorScheme });
        await page.setViewportSize({ width, height: 900 });
        await page.goto(target.path);
        await target.ready(page);
        const results = await new AxeBuilder({ page }).analyze();
        expect(results.violations).toEqual([]);
      });
    }
  }
}

test("the Era machine's last season is said on the page, before any choice is made", async ({ page }) => {
  await page.goto(ERAS);
  await expect(
    page.getByText("The Era machine's seasons end at 2023-24. The other tools use seasons to 2025-26."),
  ).toBeVisible();
});

test("the era page shows the loading, failed and retry states", async ({ page }) => {
  await page.goto(`${ERAS}?case=slow`);
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Marlo");
  await page.getByRole("option", { name: "Marlo Quill" }).click();
  await expect(page.getByText("The new numbers are on their way.")).toBeVisible();
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 1995-96" })).toBeVisible();
});

test("the era page says when the numbers fail and Retry asks again", async ({ page }) => {
  await page.goto(`${ERAS}?case=broken`);
  await chooseMarlo(page);
  await expect(page.getByText("The numbers could not be worked out.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
});

test("a failed data file shows Retry, and Retry loads the page", async ({ page }) => {
  await page.goto(`${ERAS}?case=firstFails`);
  await expect(page.getByText("The data did not load")).toBeVisible();
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Move a player to another season" })).toBeVisible();
});

test("the real era page answers the chosen player from the served files, with no sample note", async ({ page }) => {
  await serveFixtures(page);
  await page.goto("/eras/");
  await chooseMarlo(page);
  await expect(page.getByRole("region", { name: "Era result" }).getByRole("table")).toBeVisible();
  await expect(page.getByText("Sample numbers, made up to test the look.")).toHaveCount(0);
  await expect(page.getByText(/not connected/i)).toHaveCount(0);
});

test("the system fit page shows its verdict first", async ({ page }) => {
  await page.goto(FIT);
  await expect(page.getByText("Do not use this to pick players.")).toBeVisible();
  await expect(page.getByText("Worse by 0.107, 2.7 standard errors.")).toBeVisible();
});

test("choosing a player and a team shows the offence and defence tables on one scale", async ({ page }) => {
  await page.goto(FIT);
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Dario");
  await page.getByRole("option", { name: "Dario Velasquez" }).click();
  await page.getByRole("button", { name: /^Team/ }).click();
  await page.getByRole("option").first().click();
  const result = page.getByRole("region", { name: "System fit result" });
  await expect(result.getByText("Compared with a team of average style.")).toBeVisible();
  await expect(result.getByRole("table", { name: "On offence" })).toBeVisible();
  await expect(result.getByRole("table", { name: "On defence" })).toBeVisible();
  await expect(result.getByRole("rowheader", { name: "Points" }).first()).toBeVisible();
});

test("the testing page counts its results and names the Era machine", async ({ page }) => {
  await page.goto(TESTED);
  await expect(page.getByRole("heading", { level: 1, name: "How it was tested" })).toBeVisible();
  await expect(page.getByText("1 win, 2 ties, 2 losses.")).toBeVisible();
  await expect(page.getByText("On 2,454 test games that did as well as real lineups")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Era machine" })).toBeVisible();
});

test("the system fit page asks for a player and a team before it shows numbers", async ({ page }) => {
  // A broken part switches the example off, so the page opens as it did before the example.
  await page.goto(`${FIT}?p=999999`);
  await expect(page.getByText("Choose a player and a team to see the numbers.")).toBeVisible();
  await expect(page.getByRole("table")).toHaveCount(0);
});

test("the system fit page shows the working state while the numbers come", async ({ page }) => {
  await page.goto(`${FIT}?case=slow`);
  await chooseDarioAndTeam(page);
  await expect(page.getByText("The new numbers are on their way.")).toBeVisible();
});

test("the system fit page says when the numbers fail, and Retry asks again", async ({ page }) => {
  await page.goto(`${FIT}?case=broken`);
  await chooseDarioAndTeam(page);
  await expect(page.getByText("The numbers could not be worked out.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Retry" })).toBeVisible();
});

test("the system fit page's failed data file shows Retry, and Retry loads the page", async ({ page }) => {
  await page.goto(`${FIT}?case=firstFails`);
  await expect(page.getByText("The data did not load")).toBeVisible();
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "System fit" })).toBeVisible();
});

test("the system fit page names a player with no fit data, and gives no numbers", async ({ page }) => {
  await page.goto(FIT);
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Marek");
  await page.getByRole("option", { name: "Marek Solheim" }).click();
  await page.getByRole("button", { name: /^Team/ }).click();
  await page.getByRole("option").first().click();
  await expect(
    page.getByText("There is not enough data on Marek Solheim for this, so pick someone else."),
  ).toBeVisible();
  await expect(page.getByRole("region", { name: "System fit result" }).getByRole("table")).toHaveCount(0);
});

test("the system fit page lists what a broken link dropped", async ({ page }) => {
  await page.goto(`${FIT}?p=1001`);
  await expect(page.getByRole("region", { name: "Left out of the shared link" })).toBeVisible();
});

test("the real system fit page answers the chosen player and team from the served files", async ({ page }) => {
  await serveFixtures(page);
  await page.goto("/fit/");
  await chooseDarioAndTeam(page);
  const result = page.getByRole("region", { name: "System fit result" });
  await expect(result.getByRole("table", { name: "On offence" })).toBeVisible();
  await expect(result.getByRole("table", { name: "On defence" })).toBeVisible();
  await expect(page.getByText(/not connected/i)).toHaveCount(0);
});

test("the real testing page shows its loading state, then its numbers from the served file", async ({ page }) => {
  await serveFixtures(page);
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/data/meta.json", async (route) => {
    await gate;
    await route.fallback();
  });
  await page.goto(TESTED_REAL);
  await expect(page.getByText("Loading the data")).toBeVisible();
  release();
  await expect(page.getByText("1 win, 2 ties, 2 losses.")).toBeVisible();
});

test("the real testing page says when its data fails, and Retry loads it", async ({ page }) => {
  await serveFixtures(page);
  let failed = false;
  await page.route("**/data/meta.json", async (route) => {
    if (failed) {
      await route.fallback();
      return;
    }
    failed = true;
    await route.fulfill({ status: 500, body: "" });
  });
  await page.goto(TESTED_REAL);
  await expect(page.getByText("The data did not load")).toBeVisible();
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText("1 win, 2 ties, 2 losses.")).toBeVisible();
});

test("the testing page's numbers and their headers sit at the end of their column on a desktop", async ({
  page,
}) => {
  test.skip((page.viewportSize()?.width ?? 0) < 720, "the phone layout stacks each cell with its label");
  await serveFixtures(page);
  await page.goto(TESTED_REAL);
  const table = page.getByRole("table", { name: "Test seasons the model had not seen" });
  const header = table.getByRole("columnheader", { name: "Share" });
  const value = table.getByRole("cell", { name: "62%" }).first();
  for (const cell of [header, value]) {
    await expect(cell).toHaveCSS("text-align", "end");
  }
});

test("a shared link opens ready, with its numbers and its own caption", async ({ page }) => {
  await page.goto(`${ERAS}?p=1001&from=2023-24&to=2010-11`);
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 2010-11" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Era result" }).getByRole("table")).toHaveAccessibleName(
    "Marlo Quill in 2023-24, moved to 2010-11",
  );
});

test("Swap seasons swaps the season played and the season to move to", async ({ page }) => {
  await page.goto(ERAS);
  await chooseMarlo(page);
  const strip = page.getByRole("listbox", { name: "Season to move to" });
  await tabTo(page, strip);
  await page.keyboard.press("ArrowRight");
  await page.getByRole("button", { name: "Swap seasons" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 2023-24" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Season played.*2010-11/ })).toBeVisible();
});

test("the era page keeps the old caption until the new numbers come, and then says its own seasons", async ({
  page,
}) => {
  await page.goto(`${ERAS}?case=slow`);
  await chooseMarlo(page);
  const table = page.getByRole("region", { name: "Era result" }).getByRole("table");
  await expect(table).toHaveAccessibleName("Marlo Quill in 2023-24, moved to 1995-96", { timeout: 5000 });
  const strip = page.getByRole("listbox", { name: "Season to move to" });
  await tabTo(page, strip);
  await page.keyboard.press("ArrowRight");
  // While the slow answer is on its way, the caption never names the season it has not shown.
  await expect(table).not.toHaveAccessibleName("Marlo Quill in 2023-24, moved to 2010-11");
  await expect(table).toHaveAccessibleName("Marlo Quill in 2023-24, moved to 2010-11", { timeout: 5000 });
});

test("the System fit page shows no old numbers under another team's name while the new ones load", async ({
  page,
}) => {
  await page.goto(`${FIT}?case=slow`);
  await chooseDarioAndTeam(page);
  await expect(page.getByRole("table", { name: "On offence" })).toBeVisible({ timeout: 5000 });
  await page.getByRole("button", { name: /^Team/ }).click();
  await page.getByRole("option").nth(1).click();
  await expect(page.getByRole("table", { name: "On offence" })).toHaveCount(0);
  await expect(page.getByRole("table", { name: "On offence" })).toBeVisible({ timeout: 5000 });
});

test("the era choices can be reached and used from the keyboard alone", async ({ page }) => {
  await page.goto(ERAS);
  await tabTo(page, page.getByRole("button", { name: /^Player/ }));
  await page.keyboard.press("Enter");
  await page.keyboard.type("Marlo Quill");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 1995-96" })).toBeVisible();
  await tabTo(page, page.getByRole("listbox", { name: "Season to move to" }));
  await expect(page.getByRole("region", { name: "Era result" }).getByRole("table")).toBeVisible();
});

test("the era choice buttons are at least 44 pixels high on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(ERAS);
  for (const name of [/^Player/, /^Season played/, /^Move to/]) {
    const box = await page.getByRole("button", { name }).boundingBox();
    expect(box?.height ?? 0).toBeGreaterThanOrEqual(44);
  }
});

test("the testing page puts each era score in its own stat row and baseline column", async ({ page }) => {
  await page.goto(TESTED);
  const grid = page.getByRole("table", { name: "Era machine comparisons, one row per stat" });
  await expect(grid).toBeVisible(); // reading all texts does not wait for the data
  const headers = await grid.getByRole("columnheader").allTextContents();
  const cells = await grid.getByRole("row", { name: /3-point attempts/ }).getByRole("cell").allTextContents();
  // The row header holds the stat, so the cell under header i is cells[i - 1]: each score must sit
  // under its own baseline, not just somewhere in the row.
  const under = (baseline: string): string => cells[headers.indexOf(baseline) - 1] ?? "";
  expect(under("Rank matching")).toContain("Loses");
  expect(under("Rank matching")).toContain("4.10 against 3.60");
  for (const header of headers.slice(1).filter((h) => h !== "Rank matching")) {
    expect(under(header)).not.toContain("Loses");
  }
});

test("the testing page draws the System fit loss as a row, with its verdict in words", async ({ page }) => {
  await page.goto(TESTED);
  const table = page.getByRole("table", { name: "Comparisons for System fit" });
  const row = table.getByRole("row", { name: /Per-100 stats of players in another team/ });
  await expect(row.getByRole("cell", { name: "Loses" })).toBeVisible();
});

test("Retry after an engine failure asks again and shows the era result", async ({ page }) => {
  await page.goto(`${ERAS}?case=engineFailsOnce`);
  await chooseMarlo(page);
  await expect(page.getByText("The numbers could not be worked out.")).toBeVisible();
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByRole("region", { name: "Era result" }).getByRole("table")).toBeVisible();
});

test("Retry after an engine failure asks again and shows the System fit result", async ({ page }) => {
  await page.goto(`${FIT}?case=engineFailsOnce`);
  await chooseDarioAndTeam(page);
  await expect(page.getByText("The numbers could not be worked out.")).toBeVisible();
  await page.getByRole("button", { name: "Retry" }).click();
  const result = page.getByRole("region", { name: "System fit result" });
  await expect(result.getByRole("table", { name: "On offence" })).toBeVisible();
});

test("a choice sits in the address: Back brings it and its numbers back, and Forward goes on", async ({
  page,
}) => {
  await page.goto(ERAS);
  const before = await page.evaluate(() => history.length);
  await chooseMarlo(page);
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 1995-96" })).toBeVisible();
  // The address follows a choice a moment later, so the test waits for the choice to reach it.
  await expect(page).toHaveURL(/\?p=/);
  // One history entry for the whole page of choices: a choice replaces the address, it does not push.
  expect(await page.evaluate(() => history.length)).toBe(before);
  const choiceUrl = page.url();
  await page.goto(FIT);
  await page.goBack();
  await expect(page).toHaveURL(choiceUrl);
  await expect(page.getByRole("heading", { level: 1, name: "Marlo Quill in 1995-96" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Era result" }).getByRole("table")).toBeVisible();
  await page.goForward();
  await expect(page).toHaveURL(/\/parts\/fit\//);
});

test("System fit can be used from the keyboard alone, from the first choice to the result", async ({
  page,
}) => {
  await page.goto(FIT);
  await tabTo(page, page.getByRole("button", { name: /^Player/ }));
  await page.keyboard.press("Enter");
  await page.keyboard.type("Dario");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  await tabTo(page, page.getByRole("button", { name: /^Team/ }));
  await page.keyboard.press("Enter");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(
    page.getByRole("region", { name: "System fit result" }).getByRole("table", { name: "On offence" }),
  ).toBeVisible();
});

test("the System fit choice buttons are at least 44 pixels high on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(FIT);
  for (const name of [/^Player/, /^Team/]) {
    const box = await page.getByRole("button", { name }).boundingBox();
    expect(box?.height ?? 0).toBeGreaterThanOrEqual(44);
  }
});

test("a long player name fits a 320 pixel screen with no sideways scroll", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto(`${ERAS}?case=longName`);
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Giannis");
  await page.getByRole("option", { name: "Giannis Antetokounmpo" }).click();
  const heading = page.getByRole("heading", { level: 1, name: "Giannis Antetokounmpo in 1995-96" });
  await expect(heading).toBeVisible();
  await expectNoSidewaysScroll(page);
  const box = await heading.boundingBox();
  expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(320);
});

test("the 'Less accurate than' mark stands on the 3-point attempts row only", async ({ page }) => {
  await page.goto(ERAS);
  await chooseMarlo(page);
  const result = page.getByRole("region", { name: "Era result" });
  await expect(
    result.getByRole("row", { name: /3-point attempts/ }).getByText("Less accurate than rank matching in our tests"),
  ).toBeVisible();
  await expect(result.getByText("Less accurate than rank matching in our tests")).toHaveCount(1);
});

test("the testing page titles the team group by every tool its rows show", async ({ page }) => {
  await page.goto(TESTED);
  await expect(
    page.getByRole("region", { name: "Team builder, Player swap and Trade lab" }),
  ).toBeVisible();
});

test("the possessions sentence stands directly under the Simulator table", async ({ page }) => {
  await page.goto(TESTED);
  // Exact: the season simulator's section is a region too, and its name contains "simulator".
  const section = page.getByRole("region", { name: "Simulator", exact: true });
  await expect(section.getByRole("table")).toBeVisible();
  // The possessions sentence is the first thing under the table; the lineup check follows it.
  const under = await section.evaluate((el) => {
    const holder = Array.from(el.children).find((c) => c.querySelector("table") !== null);
    const child = holder?.nextElementSibling;
    return { tag: child?.tagName ?? "", text: child?.textContent ?? "" };
  });
  expect(under.tag).toBe("P");
  expect(under.text).toMatch(/^In the simulator's test games, /);
});

test("the phone notes name only the marks and lines that are drawn at that width", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(ERAS);
  await chooseMarlo(page);
  await expect(page.getByText("Moved is the same season in another league.")).toBeVisible();
  await expect(page.getByText("The dot is the same season")).toHaveCount(0);
  await page.goto(FIT);
  await chooseDarioAndTeam(page);
  await expect(page.getByText("The line marks no change.")).toBeHidden();
  await page.setViewportSize({ width: 1360, height: 900 });
  await expect(page.getByText("The line marks no change.")).toBeVisible();
});

test("at 320 pixels the change and the range of a System fit row keep 8 pixels or more apart", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 844 });
  await page.goto(FIT);
  await chooseDarioAndTeam(page);
  const gaps = await page.getByRole("table", { name: "On offence" }).evaluate((table) =>
    Array.from(table.querySelectorAll("tbody tr")).map((row) => {
      const [change, range] = Array.from(row.querySelectorAll("td"));
      const edge = (cell: Element | undefined, side: "left" | "right"): number => {
        const box = document.createRange();
        box.selectNodeContents(cell ?? row);
        return box.getBoundingClientRect()[side];
      };
      return edge(range, "left") - edge(change, "right");
    }),
  );
  expect(gaps.length).toBeGreaterThan(0);
  for (const gap of gaps) expect(gap).toBeGreaterThanOrEqual(8);
});

/** What the page shows in one drawn frame, for tests that must miss no moment between two answers. */
interface Frame {
  readonly height: number;
  /** The player and team buttons together, so a change of either one is seen. */
  readonly choice: string;
  readonly table: string;
  readonly note: boolean;
}

const HEIGHT_SIZES = [
  { label: "on a phone", width: 390, height: 844 },
  { label: "at 1360 wide", width: 1360, height: 800 },
] as const;

/** Changes the team: the first team gives way to the last one. */
async function changeTeam(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^Team/ }).click();
  // The sample's numbers for the first and the last team differ; for two neighbours they read alike.
  await page.getByRole("option").last().click();
}

/** Changes the player: Dario Velasquez gives way to Pell Ostrander, on the same team. */
async function changePlayer(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^Player/ }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Pell");
  await page.getByRole("option", { name: "Pell Ostrander" }).click();
}

for (const size of HEIGHT_SIZES) {
  for (const change of [
    { name: "a new team", run: changeTeam },
    { name: "a new player", run: changePlayer },
  ]) {
    test(`${size.label}, ${change.name} keeps the test note and the page height, and never shows the old numbers`, async ({
      page,
    }) => {
      await page.setViewportSize({ width: size.width, height: size.height });
      await page.goto(`${FIT}?case=slow`);
      await chooseDarioAndTeam(page);
      const table = page.getByRole("table", { name: "On offence" });
      await expect(table).toBeVisible({ timeout: 5000 });
      const oldTable = (await table.textContent()) ?? "";
      const oldChoice = await page.evaluate(() =>
        Array.from(document.querySelectorAll("main button"))
          .map((b) => b.textContent ?? "")
          .filter((text) => /^(Player|Team)/.test(text))
          .join("|"),
      );
      // Every frame is kept, so a short jump or a flash of old numbers cannot slip between two checks.
      const frames = await page.evaluateHandle(() => {
        const seen: Frame[] = [];
        const look = (): void => {
          const buttons = Array.from(document.querySelectorAll("main button"));
          seen.push({
            height: document.documentElement.scrollHeight,
            choice: buttons
              .filter((b) => /^(Player|Team)/.test(b.textContent ?? ""))
              .map((b) => b.textContent ?? "")
              .join("|"),
            table: document.querySelector("main table")?.textContent ?? "",
            note: document.body.innerText.includes("This is an estimate."),
          });
          requestAnimationFrame(look);
        };
        look();
        return seen;
      });
      await change.run(page);
      await expect(page.getByText("The new numbers are on their way.")).toBeVisible();
      await expect(table).toBeVisible({ timeout: 5000 });
      const newTable = (await table.textContent()) ?? "";
      expect(newTable).not.toBe(oldTable);

      const seen = await frames.jsonValue();
      const underNewChoice = seen.filter((frame) => frame.choice !== "" && frame.choice !== oldChoice);
      expect(underNewChoice.some((frame) => frame.table === "")).toBe(true);
      expect(underNewChoice.filter((frame) => frame.table === oldTable)).toEqual([]);
      expect(seen.filter((frame) => !frame.note)).toEqual([]);
      const heights = seen.map((frame) => frame.height);
      expect(Math.max(...heights) - Math.min(...heights)).toBeLessThanOrEqual(80);
    });
  }
}

const FULL_LIST = "43 players match.";
const FIT_LIST = "42 players match.";
const PICKER_LINE = "Only players with enough data are listed.";

/** The fixture fit file without Marek Solheim (108), so the picker's list has someone to leave out. */
function fitFileWithoutMarek(): string {
  const file = JSON.parse(readFileSync(`${DATA_DIR}fit.json`, "utf8")) as {
    players: { playerId: number }[];
  };
  return JSON.stringify({ ...file, players: file.players.filter((p) => p.playerId !== 108) });
}

async function openPlayerPicker(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^Player/ }).click();
  await expect(page.getByRole("searchbox", { name: "Search players" })).toBeVisible();
}

async function closePicker(page: Page): Promise<void> {
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
}

test("the fit data loads behind the first view, and the player list shrinks to it only between openings", async ({
  page,
}) => {
  await serveFixtures(page);
  const asked: string[] = [];
  page.on("request", (request) => asked.push(new URL(request.url()).pathname));
  const askedForFit = (): boolean => asked.some((path) => path.endsWith("/data/fit.json"));
  const gate = (): { opened: Promise<void>; open: () => void } => {
    let open: () => void = () => undefined;
    const opened = new Promise<void>((resolve) => {
      open = resolve;
    });
    return { opened, open };
  };
  const teams = gate();
  const fit = gate();
  // A broken part keeps the page off the example, so the first view does not wait for the fit file.
  await page.route("**/data/teams.json", async (route) => {
    await teams.opened;
    await route.fallback();
  });
  await page.route("**/data/fit.json", async (route) => {
    await fit.opened;
    await route.fulfill({ status: 200, contentType: "application/json", body: fitFileWithoutMarek() });
  });

  await page.goto("/fit/?p=0");
  await expect(page.getByText("Loading the data")).toBeVisible();
  await expect.poll(() => asked.some((path) => path.endsWith("/data/teams.json"))).toBe(true);
  expect(askedForFit()).toBe(false);
  teams.open();

  // The page is ready while the fit data still waits, and nobody has opened the picker.
  await expect(page.getByRole("heading", { level: 1, name: "System fit" })).toBeVisible();
  await expect.poll(askedForFit).toBe(true);
  await expect(page.getByText(PICKER_LINE)).toBeHidden();
  const result = page.getByRole("region", { name: "System fit result" });
  const topBefore = (await result.boundingBox())?.y;

  // The data comes while the picker is open: its rows must not change under the visitor's finger.
  await openPlayerPicker(page);
  await expect(page.getByText(FULL_LIST)).toBeVisible();
  const arrived = page.waitForEvent("requestfinished", (r) => r.url().endsWith("/data/fit.json"));
  fit.open();
  await arrived;
  // The line behind the dialog shows once the page has read the file; only then is the list judged.
  await expect(page.getByText(PICKER_LINE)).toBeVisible();
  await expect(page.getByText(FULL_LIST)).toBeVisible();
  await closePicker(page);
  expect((await result.boundingBox())?.y).toBe(topBefore);

  await openPlayerPicker(page);
  await expect(page.getByText(FIT_LIST)).toBeVisible();
  await page.getByRole("searchbox", { name: "Search players" }).fill("Marek");
  await expect(page.getByText('No player matches "Marek".')).toBeVisible();
});

test("the player list stays full when the fit data fails, and each opening tries once more", async ({
  page,
}) => {
  await serveFixtures(page);
  let requests = 0;
  await page.route("**/data/fit.json", async (route) => {
    requests += 1;
    if (requests < 3) {
      await route.fulfill({ status: 500, body: "" });
      return;
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: fitFileWithoutMarek() });
  });
  await page.goto("/fit/");
  await expect.poll(() => requests).toBe(1);

  await openPlayerPicker(page);
  await expect.poll(() => requests).toBe(2);
  await expect(page.getByText(FULL_LIST)).toBeVisible();
  await closePicker(page);
  await expect(page.getByText(PICKER_LINE)).toBeHidden();
  expect(requests).toBe(2);

  await openPlayerPicker(page);
  await expect(page.getByText(PICKER_LINE)).toBeVisible();
  expect(requests).toBe(3);
  await closePicker(page);
  await openPlayerPicker(page);
  await expect(page.getByText(FIT_LIST)).toBeVisible();
  expect(requests).toBe(3);
});

test("the 'Both are estimates' mark stands on the 3-point percentage row only", async ({ page }) => {
  await page.goto(ERAS);
  await chooseMarlo(page);
  const result = page.getByRole("region", { name: "Era result" });
  const mark = "Both are estimates, evened out for few shots";
  await expect(result.getByRole("row", { name: /3-point percentage/ }).getByText(mark)).toBeVisible();
  await expect(result.getByText(mark)).toHaveCount(1);
});

test.describe("testing page opens at the season simulator section", () => {
  const SECTION = { level: 2, name: "Season simulator", exact: true } as const;

  test("a link from the season page lands on the section, in view", async ({ page }) => {
    await page.goto("/parts/season/");
    await page.getByRole("button", { name: "Play 2,000 seasons", exact: true }).click();
    await page.getByRole("main").getByRole("link", { name: "How it was tested", exact: true }).click();
    await expect(page).toHaveURL(/\/tested\/#season-simulator$/);
    await expect(page.getByRole("heading", SECTION)).toBeInViewport({ timeout: 10000 });
  });

  test("opening the address with the section's hash shows the section, and a reload keeps it in view", async ({ page }) => {
    await page.goto(`${TESTED}#season-simulator`);
    await expect(page.getByRole("heading", SECTION)).toBeInViewport({ timeout: 10000 });
    await page.reload();
    await expect(page.getByRole("heading", SECTION)).toBeInViewport({ timeout: 10000 });
  });

  test("an unknown hash leaves the page at the top", async ({ page }) => {
    await page.goto(`${TESTED}#no-such-section`);
    await expect(page.getByRole("heading", { level: 1, name: "How it was tested" })).toBeInViewport();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
  });

  test("the page is not moved again once the visitor has scrolled away", async ({ page }) => {
    await page.goto(`${TESTED}#season-simulator`);
    await expect(page.getByRole("heading", SECTION)).toBeInViewport({ timeout: 10000 });
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    const bottom = await page.evaluate(() => window.scrollY);
    await page.waitForTimeout(600);
    expect(await page.evaluate(() => window.scrollY)).toBe(bottom);
  });
});
