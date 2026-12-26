import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

const PAGE = "/parts/ui/";
const FIELD_PROMPT = "Point at a dot, tap it, or use the arrow keys.";
const FIELD_NO_ROOM = "The dots do not fit here, so switch on Show as table to see every season.";
const HISTOGRAM_PROMPT = "Point at a bar, tap it, or use the arrow keys.";

async function openPicker(page: Page, button: string): Promise<void> {
  await page.getByRole("button", { name: button, exact: true }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
}

test("the player search finds an accented name with plain letters, and says so when nothing matches", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("nunez");
  await expect(page.getByRole("option", { name: /Mateo Ñúñez-Ruiz/ })).toBeVisible();
  await page.getByRole("searchbox").fill("zzzz");
  await expect(page.getByText('No player matches "zzzz".')).toBeVisible();
  await page.getByRole("button", { name: "Clear search" }).click();
  await expect(page.getByRole("option", { name: /Mateo Ñúñez-Ruiz/ })).toBeVisible();
});

test("a player who cannot be picked is shown disabled with the reason", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const option = page.getByRole("option", { name: /Dario Velasquez/ });
  await expect(option).toHaveAttribute("aria-disabled", "true");
  await expect(option).toContainText("G, already on this team");
});

test("picking a player reports the pick and closes the dialog", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("option", { name: /Mateo Ñúñez-Ruiz/ }).click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByText("Picked: player 103")).toBeVisible();
});

test("focus goes into the dialog, Escape closes it, and focus returns to the button", async ({
  page,
}) => {
  await page.goto(PAGE);
  const button = page.getByRole("button", { name: "Add a player", exact: true });
  await button.click();
  await expect(page.getByRole("searchbox")).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(button).toBeFocused();
});

const SIDE_PAGES = [PAGE, "/parts/team/"];
// 508, 640 and 1188 are where a label starts to wrap on one figure of a row and not on its neighbour.
const SIDE_WIDTHS = [320, 390, 508, 640, 768, 1024, 1188, 1360];

/** The top of each side figure's number, grouped by the row of figures it sits in. */
async function sideNumberTopsByRow(page: Page): Promise<number[][]> {
  return page.evaluate(() => {
    const rows: { top: number; numbers: number[] }[] = [];
    for (const figure of document.querySelectorAll('[data-size="side"]')) {
      const number = figure.querySelector(":scope > p:last-of-type > span:first-child");
      if (number === null) continue;
      const top = figure.getBoundingClientRect().top;
      const numberTop = number.getBoundingClientRect().top;
      const row = rows.find((r) => Math.abs(r.top - top) < 1);
      if (row === undefined) rows.push({ top, numbers: [numberTop] });
      else row.numbers.push(numberTop);
    }
    return rows.map((row) => row.numbers);
  });
}

for (const path of SIDE_PAGES) {
  for (const width of SIDE_WIDTHS) {
    test(`side figures in one row keep their numbers level at ${width}px on ${path}, even when one label wraps`, async ({
      page,
    }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(path);
      await expect
        .poll(() => page.locator('[data-size="side"]').count(), { timeout: 15_000 })
        .toBeGreaterThanOrEqual(2);
      for (const numbers of await sideNumberTopsByRow(page)) {
        const spread = Math.max(...numbers) - Math.min(...numbers);
        expect(spread, `numbers in one row at ${numbers.join(", ")}`).toBeLessThanOrEqual(1);
      }
    });
  }
}

/** The top and line height of each side figure's range line, grouped by the row of figures it sits in. */
async function sideRangeLinesByRow(page: Page): Promise<{ top: number; lineHeight: number }[][]> {
  return page.evaluate(() => {
    const rows: { top: number; lines: { top: number; lineHeight: number }[] }[] = [];
    for (const figure of document.querySelectorAll('[data-size="side"]')) {
      const range = figure.querySelector(":scope > p:last-of-type > span:last-child");
      if (range === null) continue;
      const top = figure.getBoundingClientRect().top;
      const line = {
        top: range.getBoundingClientRect().top,
        lineHeight: parseFloat(getComputedStyle(range).lineHeight),
      };
      const row = rows.find((r) => Math.abs(r.top - top) < 1);
      if (row === undefined) rows.push({ top, lines: [line] });
      else row.lines.push(line);
    }
    return rows.map((row) => row.lines);
  });
}

test("the range lines of two side figures at 508px start level and have the same line distance on /parts/ui/", async ({
  page,
}) => {
  await page.setViewportSize({ width: 508, height: 900 });
  await page.goto("/parts/ui/");
  await expect
    .poll(() => page.locator('[data-size="side"]').count(), { timeout: 15_000 })
    .toBeGreaterThanOrEqual(2);
  const rows = (await sideRangeLinesByRow(page)).filter((row) => row.length >= 2);
  expect(rows.length, "a row with two side figures at 508px").toBeGreaterThanOrEqual(1);
  for (const row of rows) {
    const tops = row.map((line) => line.top);
    expect(Math.max(...tops) - Math.min(...tops), `range lines at ${tops.join(", ")}`).toBeLessThanOrEqual(1);
    const distances = row.map((line) => line.lineHeight);
    expect(new Set(distances).size, `line distances ${distances.join(", ")}`).toBe(1);
  }
});

test("the player picker shows its note in one quiet line under the match count", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const note = page.getByText("Sample players, not real ones.");
  await expect(note).toBeVisible();
  const countLine = page.getByText(/^\d+ players match\.$/);
  await expect(countLine).toBeVisible();
  const countBox = await countLine.boundingBox();
  const noteBox = await note.boundingBox();
  if (countBox === null || noteBox === null) throw new Error("the count or the note has no box");
  expect(noteBox.y).toBeGreaterThanOrEqual(countBox.y + countBox.height);
});

test("ArrowDown in the search box moves focus to the first option", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("nunez");
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("option", { name: /Mateo Ñúñez-Ruiz/ })).toBeFocused();
});

test("ArrowUp from the first option goes back to the search box", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("nunez");
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("option", { name: /Mateo Ñúñez-Ruiz/ })).toBeFocused();
  await page.keyboard.press("ArrowUp");
  await expect(page.getByRole("searchbox")).toBeFocused();
});

test("Enter in the search box picks the one player left", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("nunez");
  await expect(page.getByText("1 player matches.")).toBeVisible();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByText("Picked: player 103")).toBeVisible();
});

test("Enter in the search box picks nothing while more than one player is left", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("a");
  await expect(page.getByText(/^\d+ players match\.$/)).toBeVisible();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByText(/^Picked: player/)).toHaveCount(0);
});

test("ArrowUp from the first option that can be picked goes back to the search box, past disabled rows", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  // The unfiltered list starts with a row that cannot be picked; the first pickable row is below it.
  await expect(page.getByRole("option").first()).toContainText("already on this team");
  await page.keyboard.press("ArrowDown");
  const firstPickable = page.locator('[role="option"]:not([aria-disabled="true"])').first();
  await expect(firstPickable).toBeFocused();
  await page.keyboard.press("ArrowUp");
  await expect(page.getByRole("searchbox")).toBeFocused();
});

test("ArrowDown from the search box goes to the first option that can be picked, after Shift+Tab too", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const firstPickable = page.locator('[role="option"]:not([aria-disabled="true"])').first();
  await expect(page.getByRole("option").first()).toContainText("already on this team");
  await page.keyboard.press("ArrowDown");
  await expect(firstPickable).toBeFocused();
  await page.keyboard.press("ArrowDown");
  await expect(page.locator('[role="option"]:not([aria-disabled="true"])').nth(1)).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(page.getByRole("searchbox")).toBeFocused();
  await page.keyboard.press("ArrowDown");
  await expect(firstPickable).toBeFocused();
});

test("ArrowDown from the search box does nothing when every match is disabled", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("velasquez");
  await expect(page.getByRole("option")).toHaveCount(1);
  await expect(page.getByRole("option")).toHaveAttribute("aria-disabled", "true");
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("searchbox")).toBeFocused();
});

test("typing a letter in the list moves focus to the next enabled option that starts with it", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.getByRole("searchbox").fill("");
  await page.keyboard.press("Tab");
  await page.keyboard.type("o");
  await expect(page.getByRole("option", { name: /^Owen Pike/ })).toBeFocused();
});

test("a click outside the dialog and the Close button both close it", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  await page.mouse.click(4, 4);
  await expect(page.getByRole("dialog")).toBeHidden();
  await openPicker(page, "Add a player");
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await expect(page.getByRole("dialog")).toBeHidden();
});

test("the season picker opens with the current season focused", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Pick a season");
  await expect(page.getByRole("option", { name: "2025-26" })).toBeFocused();
});

test("a season and a team can be picked from their lists", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Pick a season");
  await page.getByRole("option", { name: "2024-25" }).click();
  await expect(page.getByText("Picked: season 2024-25")).toBeVisible();
  await openPicker(page, "Pick a team");
  await page.getByRole("option", { name: /Bayport/ }).click();
  await expect(page.getByText("Picked: team 2")).toBeVisible();
});

test("the team field reads out a dot: the first arrow press reads the dot nearest the estimate", async ({
  page,
}) => {
  await page.goto(PAGE);
  const plot = page.getByRole("group", { name: /Team seasons by net rating/ }).first();
  const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
  await expect(readout).toHaveText(FIELD_PROMPT);
  await plot.focus();
  await page.keyboard.press("ArrowRight");
  await expect(readout).toHaveText(/\d{4}-\d{2}: [+\u2212]?\d/);
});

test("the team field reads out a dot under the pointer", async ({ page }) => {
  await page.goto(PAGE);
  const plot = page.getByRole("group", { name: /Team seasons by net rating/ }).first();
  const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
  const width = await plot.evaluate((el) => el.clientWidth);
  await plot.hover({ position: { x: width / 2, y: 232 } });
  await expect(readout).toHaveText(/\d{4}-\d{2}: [+\u2212]?\d/);
});

test.describe("touch", () => {
  test.use({ hasTouch: true });

  test("a tap reads a dot and the read-out stays after the finger lifts", async ({ page }) => {
    await page.goto(PAGE);
    const plot = page.getByRole("group", { name: /Team seasons by net rating/ }).first();
    const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
    const width = await plot.evaluate((el) => el.clientWidth);
    await plot.tap({ position: { x: width / 2, y: 232 } });
    await expect(readout).toHaveText(/\d{4}-\d{2}: [+\u2212]?\d/);
    await page.waitForTimeout(300);
    await expect(readout).toHaveText(/\d{4}-\d{2}: [+\u2212]?\d/);
  });
});

test("the table view shows the same field as a real table, and the chart comes back after it", async ({
  page,
}) => {
  await page.goto(PAGE);
  await page.getByText("Show as table").first().click();
  await expect(page.getByRole("table", { name: "Team seasons by net rating" })).toBeVisible();
  await page.getByText("Show as table").first().click();
  const plot = page.getByRole("group", { name: /Team seasons by net rating/ }).first();
  await plot.focus();
  await page.keyboard.press("ArrowRight");
  await expect(plot.locator("xpath=following-sibling::p[@aria-live='polite']")).toHaveText(
    /\d{4}-\d{2}: [+\u2212]?\d/,
  );
});

test("the margin histogram reads out a bar by the arrow keys and by the pointer", async ({ page }) => {
  await page.goto(PAGE);
  const plot = page.getByRole("group", { name: /Games by final margin/ }).first();
  const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
  await expect(readout).toHaveText(HISTOGRAM_PROMPT);
  await plot.focus();
  await page.keyboard.press("ArrowRight");
  await expect(readout).toContainText(/win by|Level/);
  const first = await readout.textContent();
  await page.keyboard.press("ArrowRight");
  await expect(readout).not.toHaveText(first ?? "");
  const box = await plot.boundingBox();
  if (box === null) throw new Error("the plot has no box");
  await page.mouse.move(box.x + box.width * 0.2, box.y + box.height - 6);
  await expect(readout).toContainText(/win by|Level/);
});

test("the margin histogram table lists the margins", async ({ page }) => {
  await page.goto(PAGE);
  await page
    .getByRole("figure")
    .filter({ hasText: "games. Average margin:" })
    .getByText("Show as table")
    .click();
  const table = page.getByRole("table", { name: "Games by final margin" });
  await expect(table).toBeVisible();
  await expect(table.getByRole("row").nth(1)).toContainText(/win by|Level/);
});

test("the minutes slider moves in tenths from the keys and shows the value", async ({ page }) => {
  await page.goto(PAGE);
  const slider = page.getByRole("slider", { name: /Minutes for Mateo/ });
  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await expect(slider).toHaveAttribute("aria-valuetext", "24.1");
  await expect(page.getByText("24.1", { exact: true })).toBeVisible();
});

test("a retry on an error reloads the state", async ({ page }) => {
  await page.goto(PAGE);
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText("Retry worked")).toBeVisible();
});

test("the page shows the full 570-season field as well as the small one", async ({ page }) => {
  await page.goto(PAGE);
  await expect(page.getByText("570 real team seasons by net rating")).toBeVisible();
});

for (const width of [320, 390, 768, 1360]) {
  test(`chart text is at least 12px and tick labels do not overlap at ${width}px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const small = await page.evaluate(() =>
      [...document.querySelectorAll<HTMLElement>("main [class*='tick']")]
        .map((el) => parseFloat(getComputedStyle(el).fontSize))
        .filter((size) => size < 12),
    );
    expect(small).toEqual([]);
    const overlaps = await page.evaluate(() => {
      const boxes = [...document.querySelectorAll<HTMLElement>("main [class*='tick']")].map((el) =>
        el.getBoundingClientRect(),
      );
      let count = 0;
      for (let i = 0; i < boxes.length; i += 1) {
        for (let j = i + 1; j < boxes.length; j += 1) {
          const a = boxes[i];
          const b = boxes[j];
          if (a && b && a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom) {
            count += 1;
          }
        }
      }
      return count;
    });
    expect(overlaps).toBe(0);
    await expectNoSidewaysScroll(page);
  });
}

for (const scheme of ["light", "dark"] as const) {
  for (const width of [390, 1360]) {
    test(`the test page has no axe violations in ${scheme} at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(PAGE);
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations.map((v) => v.id)).toEqual([]);
    });
  }
}

for (const scheme of ["light", "dark"] as const) {
  test(`each chart's Show as table switch is a named switch a keyboard user reaches, and its open table has no axe violations at 390px in ${scheme}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(PAGE);
    const switches = page.getByRole("switch", { name: "Show as table" });
    const total = await switches.count();
    expect(total).toBeGreaterThanOrEqual(2);
    for (let i = 0; i < total; i += 1) {
      const toggle = switches.nth(i);
      await toggle.focus();
      await expect(toggle).toBeFocused();
      expect(await toggle.evaluate((el) => el.tabIndex)).toBe(0);
      // One table at a time: two charts of the same kind on this page share a table name.
      await page.keyboard.press("Space");
      await expect(toggle).toBeChecked();
      const results = await new AxeBuilder({ page }).analyze();
      expect(results.violations.map((v) => v.id)).toEqual([]);
      await page.keyboard.press("Space");
      await expect(toggle).not.toBeChecked();
    }
  });
}

test("the player picker dialog has no axe violations at 390px", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const results = await new AxeBuilder({ page }).analyze();
  expect(results.violations.map((v) => v.id)).toEqual([]);
});

/** The two lists that open with a current item: the season picker and the team picker. */
const CURRENT_PICKERS = [
  {
    button: "Pick a season",
    current: "2025-26",
    other: "2024-25",
    third: "2023-24",
    pickedCurrent: "Picked: season 2025-26",
    pickedOther: "Picked: season 2024-25",
  },
  {
    button: "Pick a team",
    current: "Northfield Kestrels",
    other: "Bayport Lanterns",
    third: "Halvard Tides",
    pickedCurrent: "Picked: team 1",
    pickedOther: "Picked: team 2",
  },
] as const;

for (const picker of CURRENT_PICKERS) {
  test.describe(`${picker.button}, with a current item`, () => {
    test("Escape closes the dialog and gives focus back to its button", async ({ page }) => {
      await page.goto(PAGE);
      const button = page.getByRole("button", { name: picker.button, exact: true });
      await button.click();
      await expect(page.getByRole("dialog")).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(button).toBeFocused();
    });

    test("Enter on another option picks it and closes the dialog", async ({ page }) => {
      await page.goto(PAGE);
      await openPicker(page, picker.button);
      await expect(page.getByRole("option", { name: picker.current })).toBeFocused();
      await page.keyboard.press("ArrowDown");
      await expect(page.getByRole("option", { name: picker.other })).toBeFocused();
      await page.keyboard.press("Enter");
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(page.getByText(picker.pickedOther, { exact: true })).toBeVisible();
    });

    test("Space on another option picks it and closes the dialog", async ({ page }) => {
      await page.goto(PAGE);
      await openPicker(page, picker.button);
      await page.keyboard.press("ArrowDown");
      await expect(page.getByRole("option", { name: picker.other })).toBeFocused();
      await page.keyboard.press(" ");
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(page.getByText(picker.pickedOther, { exact: true })).toBeVisible();
    });

    test("a click on another option picks it and closes the dialog", async ({ page }) => {
      await page.goto(PAGE);
      await openPicker(page, picker.button);
      await page.getByRole("option", { name: picker.other }).click();
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(page.getByText(picker.pickedOther, { exact: true })).toBeVisible();
    });

    test("a click on the current option picks it and closes the dialog", async ({ page }) => {
      await page.goto(PAGE);
      await openPicker(page, picker.button);
      await page.getByRole("option", { name: picker.current }).click();
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(page.getByText(picker.pickedCurrent, { exact: true })).toBeVisible();
    });

    test("Enter on the current option picks it and closes the dialog", async ({ page }) => {
      await page.goto(PAGE);
      await openPicker(page, picker.button);
      await page.keyboard.press("Enter");
      await expect(page.getByRole("dialog")).toBeHidden();
      await expect(page.getByText(picker.pickedCurrent, { exact: true })).toBeVisible();
    });
  });
}

for (const width of [390, 1360]) {
  test(`the minutes thumb sits on the centre line of the track and at its value at ${width}px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const slider = page.getByRole("slider", { name: /Minutes for Mateo/ });
    const min = Number(await slider.getAttribute("min"));
    const max = Number(await slider.getAttribute("max"));
    const value = Number(await slider.inputValue());
    // The slider's input sits in a visually hidden box inside the thumb, which sits in the track.
    const thumb = await slider.locator("xpath=../..").boundingBox();
    const track = await slider.locator("xpath=../../..").boundingBox();
    if (thumb === null || track === null) throw new Error("the thumb or the track has no box");
    const thumbX = thumb.x + thumb.width / 2;
    const thumbY = thumb.y + thumb.height / 2;
    expect(Math.abs(thumbY - (track.y + track.height / 2))).toBeLessThanOrEqual(1);
    expect(Math.abs(thumbX - (track.x + (track.width * (value - min)) / (max - min)))).toBeLessThanOrEqual(1);
  });
}

test("with forced colours, range mark bars and dots stand out and team field dots take the text colour", async ({
  page,
}) => {
  await page.emulateMedia({ forcedColors: "active" });
  await page.goto(PAGE);
  const result = await page.evaluate(() => {
    const background = getComputedStyle(document.body).backgroundColor;
    const bars = [...document.querySelectorAll<HTMLElement>("[data-role='bar'], [data-role='dot']")];
    const dots = [...document.querySelectorAll<SVGElement>("circle[data-inside]")];
    return {
      background,
      // Forced colours make the text colour the system's CanvasText, the colour a dot should take.
      text: getComputedStyle(document.body).color,
      marks: bars.map((el) => getComputedStyle(el).backgroundColor),
      fields: dots.map((el) => getComputedStyle(el).fill),
    };
  });
  expect(result.marks.length).toBeGreaterThan(0);
  expect(result.fields.length).toBeGreaterThan(0);
  for (const color of result.marks) expect(color).not.toBe(result.background);
  for (const fill of result.fields) expect(fill).toBe(result.text);
});

test("with forced colours, the table switch shows its track and its knob, off and on", async ({
  page,
}) => {
  await page.emulateMedia({ forcedColors: "active", reducedMotion: "reduce" });
  await page.goto(PAGE);
  const control = page.locator("label").filter({ hasText: "Show as table" }).first();
  const track = control.locator("[aria-hidden='true']");
  for (const state of ["off", "on"]) {
    if (state === "on") await control.click();
    await expect(control.getByRole("switch")).toBeChecked({ checked: state === "on" });
    const colours = await track.evaluate((el) => {
      const style = getComputedStyle(el);
      return {
        page: getComputedStyle(document.body).backgroundColor,
        track: style.backgroundColor,
        borderWidth: parseFloat(style.borderTopWidth),
        borderStyle: style.borderTopStyle,
        border: style.borderTopColor,
        knob: getComputedStyle(el, "::after").backgroundColor,
      };
    });
    expect(colours.borderStyle, state).toBe("solid");
    expect(colours.borderWidth, state).toBeGreaterThanOrEqual(1);
    expect(colours.border, state).not.toBe(colours.page);
    expect(colours.knob, state).not.toBe(colours.track);
    expect(colours.knob, state).not.toBe(colours.page);
  }
});

for (const picker of CURRENT_PICKERS) {
  test(`${picker.button}: the current item says Current and its row looks selected`, async ({
    page,
  }) => {
    await page.goto(PAGE);
    await openPicker(page, picker.button);
    const current = page.getByRole("option", { name: picker.current });
    const other = page.getByRole("option", { name: picker.other });
    await expect(current).toContainText("Current");
    await expect(other).not.toContainText("Current");
    // Focus moves off the current row with the keys, so the pointer cannot change its colour.
    await page.keyboard.press("ArrowDown");
    await expect(other).toBeFocused();
    const backgrounds = await Promise.all([
      current.evaluate((el) => getComputedStyle(el).backgroundColor),
      other.evaluate((el) => getComputedStyle(el).backgroundColor),
    ]);
    expect(backgrounds[0]).not.toBe(backgrounds[1]);
  });

  test(`${picker.button}: the current row keeps its tint when focus is on another row`, async ({
    page,
  }) => {
    await page.goto(PAGE);
    await openPicker(page, picker.button);
    // The pointer must rest on no row, because a hovered row has a colour of its own.
    await page.mouse.move(1, 1);
    await page.keyboard.press("ArrowDown");
    await expect(page.getByRole("option", { name: picker.other })).toBeFocused();
    // The colour once its change has ended: during the change it is still the focus colour.
    const background = (name: string): Promise<string> =>
      page.getByRole("option", { name }).evaluate(async (el) => {
        await Promise.all(el.getAnimations().map((animation) => animation.finished));
        return getComputedStyle(el).backgroundColor;
      });
    // The third row has neither focus nor the current mark, so only the tint can tell them apart.
    expect(await background(picker.current)).not.toBe(await background(picker.third));
  });
}

test("a load state stays in place in the page while its state changes", async ({ page }) => {
  await page.goto(PAGE);
  const waiting = page.getByRole("status").filter({ hasText: "Waiting for the numbers" });
  await expect(waiting).toBeVisible();
  await waiting.evaluate((el) => el.setAttribute("data-kept", "yes"));
  await page.getByRole("button", { name: "Finish loading", exact: true }).click();
  const done = page.getByRole("status").filter({ hasText: "Nothing matches these choices" });
  await expect(done).toHaveAttribute("data-kept", "yes");
});

test("the team field clears its read-out when a mouse points at empty space", async ({ page }) => {
  await page.goto(PAGE);
  const plot = page.getByRole("group", { name: /Team seasons by net rating/ }).first();
  const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
  const width = await plot.evaluate((el) => el.clientWidth);
  await plot.hover({ position: { x: width / 2, y: 232 } });
  await expect(readout).toHaveText(/\d{4}-\d{2}: [+\u2212]?\d/);
  await plot.hover({ position: { x: 2, y: 2 } });
  await expect(readout).toHaveText(FIELD_PROMPT);
});

test.describe("team field touch on empty space", () => {
  test.use({ hasTouch: true });

  test("a tap on empty space keeps the read-out of the dot read before", async ({ page }) => {
    await page.goto(PAGE);
    const plot = page.getByRole("group", { name: /Team seasons by net rating/ }).first();
    const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
    const width = await plot.evaluate((el) => el.clientWidth);
    await plot.tap({ position: { x: width / 2, y: 232 } });
    await expect(readout).toHaveText(/\d{4}-\d{2}: [+\u2212]?\d/);
    const before = await readout.textContent();
    await plot.tap({ position: { x: 2, y: 2 } });
    await expect(readout).toHaveText(before ?? "");
  });
});

test("a team that cannot be picked is shown disabled with the reason, and a click leaves the list open", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Pick a team");
  const option = page.getByRole("option", { name: "Cold River Foxes" });
  await expect(option).toHaveAttribute("aria-disabled", "true");
  await expect(option).toContainText("CRF, not in this season");
  // Playwright will not click an aria-disabled option by itself; force sends the click anyway.
  await option.click({ force: true });
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByText("Picked: nothing yet")).toBeVisible();
});

test("the minutes slider can be shown disabled", async ({ page }) => {
  await page.goto(PAGE);
  await expect(page.getByRole("slider", { name: /Minutes for Ty Harlow/ })).toBeDisabled();
});

test("each kind of problem shows its sentence in a status note", async ({ page }) => {
  await page.goto(PAGE);
  const sentences = [
    "Something is still missing: finish your choices to see the numbers.",
    "The minutes for Kestrels add up to 236 and must add up to 240: change them until they do.",
    "The minutes do not add up to a number, so set them again.",
    "The minutes for Mateo Ñúñez-Ruiz are not a number from 0 to 48, so set them again.",
    "A team needs five players with minutes. Lanterns has 4, so give another player minutes or add one.",
    "Mateo Ñúñez-Ruiz is on both sides, so take Mateo Ñúñez-Ruiz off one of them.",
    "Unknown player is not in this data, so pick someone else.",
    "There is not enough data on Mateo Ñúñez-Ruiz for this, so pick someone else.",
    "Mateo Ñúñez-Ruiz did not play in 1995-96, so pick another season.",
  ];
  for (const sentence of sentences) {
    await expect(page.getByRole("status").filter({ hasText: sentence })).toBeVisible();
  }
});

test("a big figure says its range in the words the page gives", async ({ page }) => {
  await page.goto(PAGE);
  await expect(
    page.getByText("Between 0.0 and 2.0 from game to game luck in the simulation"),
  ).toBeVisible();
});

for (const width of [320, 360, 390]) {
  test(`the roster table fits the screen at ${width}px with no sideways scroll`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const fits = await page
      .getByRole("table", { name: "Players on the sample roster" })
      .evaluate((table) => {
        const wrap = table.parentElement;
        return (wrap?.scrollWidth ?? 0) <= (wrap?.clientWidth ?? 0);
      });
    expect(fits).toBe(true);
    await expectNoSidewaysScroll(page);
  });
}

test("in a wide table the range mark fills its column, at least about 280px wide", async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 900 });
  await page.goto(PAGE);
  const table = page.getByRole("table", { name: "Players on the sample roster" });
  const row = table.getByRole("row").nth(1);
  const cell = await row.locator("td").last().boundingBox();
  const track = await table.locator("[data-role='bar']").first().locator("xpath=..").boundingBox();
  if (cell === null || track === null) throw new Error("the range cell or its mark has no box");
  expect(track.width).toBeGreaterThanOrEqual(280);
  expect(track.x + track.width).toBeLessThanOrEqual(cell.x + cell.width + 1);
});

test.describe("histogram touch", () => {
  test.use({ hasTouch: true });

  test("a tap reads a bar and the read-out stays after the finger lifts", async ({ page }) => {
    await page.goto(PAGE);
    const plot = page.getByRole("group", { name: /Games by final margin/ }).first();
    const readout = plot.locator("xpath=following-sibling::p[@aria-live='polite']");
    const width = await plot.evaluate((el) => el.clientWidth);
    await plot.tap({ position: { x: width * 0.2, y: 150 } });
    await expect(readout).toContainText(/win by|Level/);
    const read = await readout.textContent();
    await page.waitForTimeout(300);
    await expect(readout).toHaveText(read ?? "");
  });
});

for (const picker of CURRENT_PICKERS) {
  test(`${picker.button}: each option is a full control height`, async ({ page }) => {
    await page.goto(PAGE);
    await openPicker(page, picker.button);
    const option = page.getByRole("option", { name: picker.other });
    const box = await option.boundingBox();
    if (box === null) throw new Error("the option has no box");
    const viewport = page.viewportSize();
    const minimum = viewport !== null && viewport.width <= 720 ? 44 : 40;
    expect(box.height).toBeGreaterThanOrEqual(minimum);
  });
}

test("a long name in the row header keeps a column of about 7.25em at 320px", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 900 });
  await page.goto(PAGE);
  const header = page
    .getByRole("table", { name: "A long name and a double position" })
    .getByRole("rowheader", { name: "Wolfeschlegelsteinhausenbergerdorff", exact: true });
  const box = await header.boundingBox();
  const fontPx = await header.evaluate((cell) => parseFloat(getComputedStyle(cell).fontSize));
  if (box === null) throw new Error("the long name has no box");
  // Without the floor, this column is about 91px and the name takes three lines.
  expect(box.width).toBeGreaterThanOrEqual(7.25 * fontPx - 0.5);
});

test("a long player name keeps its row tall enough for all its text at 390px", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const row = await page.getByRole("option", { name: /Thaddeus/ }).evaluate((el) => {
    const first = el.firstElementChild?.getBoundingClientRect();
    const last = el.lastElementChild?.getBoundingClientRect();
    if (first === undefined || last === undefined) throw new Error("the row has no text");
    const style = getComputedStyle(el);
    return {
      content: last.bottom - first.top,
      padding: parseFloat(style.paddingTop) + parseFloat(style.paddingBottom),
      height: el.getBoundingClientRect().height,
    };
  });
  expect(row.content).toBeGreaterThan(0);
  expect(row.padding).toBeGreaterThan(0);
  // A hundredth of a pixel covers rounding in the browser's own numbers.
  expect(row.content + row.padding).toBeLessThanOrEqual(row.height + 0.01);
});

test("a figure with a space in it stays on one line in the roster table at 390px", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(PAGE);
  const lines = await page
    .getByRole("table", { name: "Players on the sample roster" })
    .getByRole("row")
    .nth(1)
    .locator("td")
    .nth(1)
    .evaluate((cell) => {
      cell.textContent = "12.5 of 48.0 min";
      const text = document.createRange();
      text.selectNodeContents(cell);
      return new Set([...text.getClientRects()].map((rect) => Math.round(rect.top))).size;
    });
  expect(lines).toBe(1);
});

for (const width of [721, 768, 1360]) {
  test(`the reference lines of the roster table share one place at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const table = page.getByRole("table", { name: "Players on the sample roster" });
    const places = await table
      .locator("[data-role='reference']")
      .evaluateAll((lines) => lines.map((line) => line.getBoundingClientRect().x));
    expect(places.length).toBeGreaterThan(1);
    expect(Math.max(...places) - Math.min(...places)).toBeLessThanOrEqual(0.5);
    const overflow = await table.evaluate((el) => {
      const wrap = el.parentElement;
      return (wrap?.scrollWidth ?? 0) - (wrap?.clientWidth ?? 0);
    });
    expect(overflow).toBe(0);
  });
}

/** How many pixels a table is wider than the box it scrolls in. */
function overflowOf(table: Element): number {
  const box = table.parentElement;
  if (box === null) throw new Error("the table has no box around it");
  return box.scrollWidth - box.clientWidth;
}

/** The words of a table drawn on more than one line. A hyphen ends a word, as a space does. */
function brokenWords(table: Element): string[] {
  const broken: string[] = [];
  const walker = document.createTreeWalker(table, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node !== null; node = walker.nextNode()) {
    for (const match of (node.textContent ?? "").matchAll(/[^\s-]+-?/g)) {
      const word = document.createRange();
      word.setStart(node, match.index);
      word.setEnd(node, match.index + match[0].length);
      const tops = new Set([...word.getClientRects()].map((rect) => Math.round(rect.top)));
      if (tops.size > 1) broken.push(match[0]);
    }
  }
  return broken;
}

for (const width of [320, 360, 390]) {
  test(`no word of the roster table breaks inside at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const table = page.getByRole("table", { name: "Players on the sample roster" });
    await expect(table.getByRole("cell", { name: "none", exact: true })).toBeVisible();
    expect(await table.evaluate(brokenWords)).toEqual([]);
  });

  test(`a single name longer than its column breaks instead of widening the table at ${width}px`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const table = page.getByRole("table", { name: "A long name and a double position" });
    expect(await table.evaluate(brokenWords)).toEqual(["Wolfeschlegelsteinhausenbergerdorff"]);
    expect(await table.evaluate(overflowOf)).toBe(0);
    await expectNoSidewaysScroll(page);
  });
}

for (const width of [320, 360, 390, 721, 768, 1360]) {
  test(`a double position stays on one line at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const lines = await page
      .getByRole("table", { name: "A long name and a double position" })
      .getByRole("cell", { name: "C-F", exact: true })
      .evaluate((cell) => {
        const text = document.createRange();
        text.selectNodeContents(cell);
        return new Set([...text.getClientRects()].map((rect) => Math.round(rect.top))).size;
      });
    expect(lines).toBe(1);
  });

  test(`the table with a very long name fits its box at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const table = page.getByRole("table", { name: "A long name and a double position" });
    expect(await table.evaluate(overflowOf)).toBe(0);
  });

  test(`the era table fits with no word broken inside at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(PAGE);
    const table = page.getByRole("table", { name: "A sample line in another era" });
    await expect(table.getByRole("cell", { name: "not recorded" }).first()).toBeVisible();
    expect(await table.evaluate(overflowOf)).toBe(0);
    expect(await table.evaluate(brokenWords)).toEqual([]);
    await expectNoSidewaysScroll(page);
  });
}

test("a team field with no room for its dots says so, and draws them again when there is room", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(PAGE);
  const figure = page.getByRole("figure").filter({ hasText: "570 real team seasons" });
  const dots = figure.locator("circle[data-inside]");
  await expect(dots).toHaveCount(570);
  await figure.evaluate((el) => {
    el.style.width = "12px";
  });
  await expect(figure.getByText(FIELD_NO_ROOM)).toBeAttached();
  await expect(dots).toHaveCount(0);
  await figure.evaluate((el) => {
    el.style.width = "";
  });
  await expect(dots).toHaveCount(570);
  expect(errors).toEqual([]);
});

for (const [name, key] of [
  ["Enter", "Enter"],
  ["Space", " "],
] as const) {
  test(`${name} on a row of the player picker picks it and closes the dialog`, async ({ page }) => {
    await page.goto(PAGE);
    await openPicker(page, "Add a player");
    await page.getByRole("searchbox").fill("mateo");
    await page.keyboard.press("Tab");
    await expect(page.getByRole("option", { name: /Mateo Ñúñez-Ruiz/ })).toBeFocused();
    await page.keyboard.press(key);
    await expect(page.getByRole("dialog")).toBeHidden();
    await expect(page.getByText("Picked: player 103")).toBeVisible();
  });
}

/**
 * Scrolls the open player list so that the first row starting below its edge shows only its top
 * quarter, and returns that row's key. The list keeps this scroll position. A row showing up to
 * about 45% loses a click made the usual way (the row is scrolled into view, then pressed); rows
 * showing 60% or more do not, so the quarter is well inside the failing range.
 */
async function halfHiddenRow(page: Page): Promise<string> {
  return page.evaluate(() => {
    const list = document.querySelector<HTMLElement>('[role="listbox"]');
    if (list === null) throw new Error("no list is open");
    const bottom = list.getBoundingClientRect().bottom;
    const row = [...list.querySelectorAll<HTMLElement>('[role="option"]')].find(
      (r) => r.getBoundingClientRect().top > bottom,
    );
    if (row === undefined) throw new Error("no row starts below the list's edge");
    const box = row.getBoundingClientRect();
    list.scrollTop += box.top - (bottom - box.height * 0.25);
    return row.dataset.key ?? "";
  });
}

test("a click on a row with a quarter in view at the bottom of a list picks it", async ({ page }) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const key = await halfHiddenRow(page);
  // The click as a reader or a test makes it: the row is scrolled into view, then pressed.
  await page.locator(`[role="option"][data-key="${key}"]`).click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByText(`Picked: player ${key}`, { exact: true })).toBeVisible();
});

test("keyboard focus still scrolls a row that is below the visible part of a list into view", async ({
  page,
}) => {
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const list = page.getByRole("listbox");
  await page.keyboard.press("ArrowDown");
  for (let step = 0; step < 8; step += 1) await page.keyboard.press("ArrowDown");
  const focused = page.locator('[role="option"][data-focused]');
  await expect(focused).toBeVisible();
  const inside = await focused.evaluate((row, listEl) => {
    const frame = (listEl as HTMLElement).getBoundingClientRect();
    const box = row.getBoundingClientRect();
    return box.top >= frame.top - 1 && box.bottom <= frame.bottom + 1;
  }, await list.elementHandle());
  expect(inside).toBe(true);
});

test("a touch drag that starts on a row still scrolls the list", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "phone", "the drag is a touch gesture, checked on the phone project");
  await page.goto(PAGE);
  await openPicker(page, "Add a player");
  const list = page.getByRole("listbox");
  const start = await page.evaluate(() => {
    const listEl = document.querySelector<HTMLElement>('[role="listbox"]');
    const row = listEl?.querySelector<HTMLElement>('[role="option"]');
    if (listEl === null || row === null || row === undefined) throw new Error("no list rows");
    const box = row.getBoundingClientRect();
    return { x: box.left + box.width / 2, y: box.top + box.height / 2 };
  });
  const session = await page.context().newCDPSession(page);
  await session.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });
  const at = (type: "touchStart" | "touchMove" | "touchEnd", y: number) =>
    session.send("Input.dispatchTouchEvent", {
      type,
      touchPoints: type === "touchEnd" ? [] : [{ x: start.x, y }],
    });
  await at("touchStart", start.y);
  for (let step = 1; step <= 10; step += 1) await at("touchMove", start.y - step * 20);
  await at("touchEnd", start.y - 200);
  await expect.poll(() => list.evaluate((el) => el.scrollTop)).toBeGreaterThan(0);
});
