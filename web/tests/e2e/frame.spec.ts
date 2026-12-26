import AxeBuilder from "@axe-core/playwright";
import { expect, type Locator, type Page, test } from "@playwright/test";

import { expectNoSidewaysScroll } from "./helpers";

const FRAME = "/parts/frame/";

/** Counts the history writes the page makes, from before the page's own scripts run. */
const COUNT_WRITES = `
  window.__replaceCount = 0;
  const replace = history.replaceState.bind(history);
  history.replaceState = (...args) => {
    window.__replaceCount += 1;
    return replace(...args);
  };
`;

/** Records when the team answer's panel appears and when its loading text does. */
const TIME_LOADING = `
  window.__panelAt = null;
  window.__loadingAt = null;
  const mark = () => {
    const panel = document.querySelector('[aria-label="Team answer"]');
    if (panel === null) return;
    const now = performance.now();
    if (window.__panelAt === null) window.__panelAt = now;
    if (window.__loadingAt === null && panel.textContent.includes("Working out the numbers")) {
      window.__loadingAt = now;
    }
  };
  new MutationObserver(mark).observe(document, { subtree: true, childList: true, characterData: true });
`;

/** Records every text the named panel's status line takes, with the time it took it. */
const RECORD_STATUS = (label: string) => `
  window.__statusHistory = [];
  const read = () => {
    const status = document.querySelector('[aria-label="${label}"] [role="status"]');
    if (status === null) return;
    const text = status.textContent ?? "";
    const last = window.__statusHistory.at(-1);
    if (last === undefined || last.text !== text) {
      window.__statusHistory.push({ text, at: performance.now() });
    }
  };
  new MutationObserver(read).observe(document, { subtree: true, childList: true, characterData: true });
  read();
`;

type StatusEntry = { text: string; at: number };

/** The texts a status line took, in order, without the empty ones: what a reader hears. */
const spoken = (history: StatusEntry[]) =>
  history.map((entry) => entry.text).filter((text) => text !== "");

const statusHistory = (page: Page) =>
  page.evaluate(() => (window as Window & { __statusHistory?: StatusEntry[] }).__statusHistory ?? []);

/** Starts the page's clock at a fixed time and stops it, so timers run only when a test runs them. */
async function pauseClock(page: Page): Promise<void> {
  await page.clock.install({ time: new Date("2026-12-23T10:00:00Z") });
  await page.clock.pauseAt(new Date("2026-12-23T10:00:01Z"));
}

/** Moves the fake clock on in 50 ms steps, so React draws each change before the next timer fires. */
async function advance(page: Page, ms: number): Promise<void> {
  for (let left = ms; left > 0; left -= 50) await page.clock.runFor(Math.min(50, left));
}

/** Advances the fake clock until the locator is in the page, failing after 20 s of fake time. */
async function advanceUntilAttached(page: Page, locator: Locator): Promise<void> {
  for (let step = 0; step < 400; step += 1) {
    if ((await locator.count()) > 0) return;
    await advance(page, 50);
  }
  throw new Error(`never attached: ${locator}`);
}

/** Advances the fake clock until no element matches the locator, failing after 20 s of fake time. */
async function advanceUntilGone(page: Page, locator: Locator): Promise<void> {
  for (let step = 0; step < 400; step += 1) {
    if ((await locator.count()) === 0) return;
    await advance(page, 50);
  }
  throw new Error(`still there: ${locator}`);
}

const region = (page: Page, name: string) => page.getByRole("region", { name, exact: true });

const CHANGE_FIRST = "Change the first player's minutes by 6";

const firstPlayer = (page: Page) =>
  page.getByRole("list", { name: "Players on the team" }).getByRole("listitem").first();

/** The history writes counted so far by COUNT_WRITES. */
const writeCount = (page: Page) =>
  page.evaluate(() => (window as Window & { __replaceCount?: number }).__replaceCount ?? 0);

/** Clicks a button without moving focus: a script click, as a reader's click would act on the page. */
function scriptClick(page: Page, label: string): Promise<void> {
  return page.evaluate((text) => {
    const button = [...document.querySelectorAll("button")].find((b) => b.textContent === text);
    button?.click();
  }, label);
}

test("a burst of changes writes the address once, after the changes stop", async ({ page }) => {
  await page.addInitScript(COUNT_WRITES);
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const before = await writeCount(page);

  // Eight changes in one synchronous run, well inside the 150 ms quiet time.
  await page.evaluate(() => {
    const button = [...document.querySelectorAll("button")].find((b) =>
      b.textContent?.includes("Change the first player's minutes by 6"),
    );
    for (let i = 0; i < 8; i += 1) button?.click();
  });
  await page.waitForTimeout(400);

  expect((await writeCount(page)) - before).toBe(1);
  expect(new URL(page.url()).search).toMatch(/[?&]t=\d+/);
});

test("Back from another page restores the state the address holds", async ({ page }) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  await page.getByRole("button", { name: "Add the next player", exact: true }).click();
  await expect.poll(() => new URL(page.url()).search).toMatch(/s=/);
  const addressWithPlayer = page.url();

  await page.getByRole("link", { name: "Answer hook test page", exact: true }).click();
  await expect(page).toHaveURL(/\/parts\/answers\/$/);
  await page.goBack();

  await expect(page).toHaveURL(addressWithPlayer);
  await expect(page.getByRole("list", { name: "Players on the team" }).getByRole("listitem")).toHaveCount(12);
});

test("a change followed at once by a link to another page leaves that address clean; Back shows the change", async ({
  page,
}) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  // One run: the change, then the link's click 20 ms later, before the quiet time has ended.
  await page.evaluate((label) => {
    const button = [...document.querySelectorAll("button")].find((b) => b.textContent === label);
    const link = [...document.querySelectorAll("a")].find(
      (a) => a.textContent === "Answer hook test page",
    );
    button?.click();
    setTimeout(() => link?.click(), 20);
  }, CHANGE_FIRST);
  await expect(page).toHaveURL(/\/parts\/answers\/$/);
  expect(new URL(page.url()).search).toBe("");

  await page.goBack();
  await expect.poll(() => new URL(page.url()).search).toMatch(/t=\d+/);
});

test("a change followed at once by Skip to content keeps the change and its history", async ({
  page,
}) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const initial = await firstPlayer(page).textContent();
  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  const skip = page.getByRole("link", { name: "Skip to content", exact: true });
  await skip.focus();
  await page.keyboard.press("Enter");
  await page.waitForTimeout(400);

  expect(new URL(page.url()).search).toMatch(/t=\d+/);
  expect(new URL(page.url()).hash).toBe("#main");
  await expect(firstPlayer(page)).not.toHaveText(initial ?? "");
});

test("a move of the hash at once, with no click, keeps the change", async ({ page }) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const initial = await firstPlayer(page).textContent();
  await scriptClick(page, CHANGE_FIRST);
  await page.evaluate(() => {
    window.location.hash = "main";
  });
  await page.waitForTimeout(400);

  expect(new URL(page.url()).hash).toBe("#main");
  expect(new URL(page.url()).search).toMatch(/t=\d+/);
  await expect(firstPlayer(page)).not.toHaveText(initial ?? "");
});

test("a link to the same tool with no state reverts the tool to its start", async ({ page }) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const initial = await firstPlayer(page).textContent();
  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  await expect(firstPlayer(page)).not.toHaveText(initial ?? "");
  await expect.poll(() => new URL(page.url()).search).toMatch(/t=\d+/);

  await page.getByRole("link", { name: "Start the frame again", exact: true }).click();
  await expect(firstPlayer(page)).toHaveText(initial ?? "");
  expect(new URL(page.url()).search).toBe("");
});

test("a hostile link opens and names what was left out", async ({ page }) => {
  await page.goto(`${FRAME}?t=99999&s=1:300,abc:4`);
  const note = page.getByRole("region", { name: "Left out of the shared link", exact: true });
  await expect(note).toBeVisible();
  await expect(note.getByText("The team is not in the data, so it was left out.")).toBeVisible();
  // The team, the unknown player and the malformed player: three parts, three sentences.
  await expect(note.getByRole("listitem")).toHaveCount(3);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
});

test("the team answer shows loading, then keeps the old answer while the new one works", async ({
  page,
}) => {
  await pauseClock(page);
  await page.goto(FRAME);
  const answer = region(page, "Team answer");
  await advanceUntilAttached(page, answer.getByText("Working out the numbers"));
  await advanceUntilAttached(page, answer.getByText("Net rating"));
  await expect(answer.getByText("Numbers updated")).toHaveCount(0);

  await page
    .getByRole("button", { name: "Change the first player's minutes by 6", exact: true })
    .click();
  await expect(answer.locator('[aria-busy="true"]')).toBeVisible();
  await expect(answer.getByText("Net rating")).toBeVisible();
  // The sample answer takes 600 ms, under the 1,000 ms a question must take to be said.
  await advance(page, 500);
  await expect(answer.getByText("Working out the new numbers")).toHaveCount(0);
  await advanceUntilAttached(page, answer.getByText("Numbers updated"));
});

test("ten answers one after another are announced once, as Numbers updated, after they rest", async ({
  page,
}) => {
  await pauseClock(page);
  await page.goto(FRAME);
  await advanceUntilAttached(page, region(page, "Team answer").getByText("Net rating"));
  await page.evaluate(() => {
    const window_ = window as Window & { __announced?: number; __working?: number };
    window_.__announced = 0;
    window_.__working = 0;
    const last = new WeakMap<Element, string>();
    new MutationObserver(() => {
      // Only the Team answer panel: the slow panel announces too, and is not part of this burst.
      for (const node of document.querySelectorAll('[aria-label="Team answer"] [role="status"]')) {
        const text = node.textContent ?? "";
        if (last.get(node) === text) continue;
        last.set(node, text);
        if (text === "Numbers updated") window_.__announced = (window_.__announced ?? 0) + 1;
        if (text === "Working out the new numbers") window_.__working = (window_.__working ?? 0) + 1;
      }
    }).observe(document.body, { subtree: true, childList: true, characterData: true });
  });
  const change = page.getByRole("button", {
    name: "Change the first player's minutes by 6",
    exact: true,
  });
  // Each answer is drawn before the next press, so ten answers arrive one after another.
  const busy = region(page, "Team answer").locator('[aria-busy="true"]');
  for (let press = 0; press < 10; press += 1) {
    await change.click();
    await expect(busy).toBeVisible();
    await advanceUntilGone(page, busy);
    // The next press comes 100 ms after the answer: well inside the rest time, so no rest may come.
    await advance(page, 100);
  }
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  // Wait past the rest time, then check that no second announcement came.
  await advance(page, 2000);
  const counts = await page.evaluate(() => {
    const window_ = window as Window & { __announced?: number; __working?: number };
    return { announced: window_.__announced, working: window_.__working };
  });
  expect(counts).toEqual({ announced: 1, working: 0 });
});

test("a change after an answer that has rested does not keep Numbers updated on screen", async ({
  page,
}) => {
  await pauseClock(page);
  await page.goto(FRAME);
  const panel = region(page, "Slow answer");
  await advanceUntilAttached(page, panel.getByText("Net rating"));
  await scriptClick(page, CHANGE_FIRST);
  await advanceUntilAttached(page, panel.getByText("Numbers updated"));

  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  const busy = panel.locator('[aria-busy="true"]');
  await expect(busy).toBeVisible();
  // Read at once, while the new question still works: the old announcement must be gone.
  const during = await panel.getByRole("status").textContent();
  expect(during).not.toBe("Numbers updated");
  await advanceUntilGone(page, busy);
});

test("a question slower than 1,000 ms says Working out once, then Numbers updated once", async ({
  page,
}) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Slow answer"));
  await page.goto(FRAME);
  const panel = region(page, "Slow answer");
  await advanceUntilAttached(page, panel.getByText("Net rating"));
  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  await advanceUntilAttached(page, panel.getByText("Numbers updated"));

  expect(spoken(await statusHistory(page))).toEqual([
    "Working out the new numbers",
    "Numbers updated",
  ]);
});

test("a question started within 1 s of an answer is said as Working out, then Numbers updated", async ({
  page,
}) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Slow answer"));
  await page.goto(FRAME);
  const panel = region(page, "Slow answer");
  await advanceUntilAttached(page, panel.getByText("Net rating"));
  // The first answer has just arrived: the next question starts well under a second later.
  await advance(page, 300);
  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  await advanceUntilAttached(page, panel.getByText("Numbers updated"));

  expect(spoken(await statusHistory(page))).toEqual([
    "Working out the new numbers",
    "Numbers updated",
  ]);
});

test("a single change is said once, as Numbers updated", async ({ page }) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Team answer"));
  await page.goto(FRAME);
  const answer = region(page, "Team answer");
  await advanceUntilAttached(page, answer.getByText("Net rating"));
  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  await advanceUntilAttached(page, answer.getByText("Numbers updated"));
  await advance(page, 1500);

  expect(spoken(await statusHistory(page))).toEqual(["Numbers updated"]);
});

test("presses 800 ms apart are said once, 1,000 ms after the last answer", async ({ page }) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Team answer"));
  await page.goto(FRAME);
  const answer = region(page, "Team answer");
  await advanceUntilAttached(page, answer.getByText("Net rating"));
  // Three presses, 800 ms apart. The sample answer takes 600 ms, so each one is drawn before the next.
  await page.evaluate((label) => {
    const button = [...document.querySelectorAll("button")].find((b) => b.textContent === label);
    const window_ = window as Window & { __lastPressAt?: number };
    for (let press = 0; press < 3; press += 1) {
      setTimeout(() => {
        window_.__lastPressAt = performance.now();
        button?.click();
      }, press * 800);
    }
  }, CHANGE_FIRST);
  await advanceUntilAttached(page, answer.getByText("Numbers updated"));

  const history = await statusHistory(page);
  expect(spoken(history)).toEqual(["Numbers updated"]);
  const lastPress = await page.evaluate(
    () => (window as Window & { __lastPressAt?: number }).__lastPressAt ?? 0,
  );
  // The last answer comes about 600 ms after its press; the rest time is counted from there.
  const announcedAt = history.find((entry) => entry.text === "Numbers updated")?.at ?? 0;
  expect(announcedAt - lastPress).toBeGreaterThanOrEqual(1500);
});

test("the first question of a page is a problem, then a good one: nothing is said until it answers, then Numbers updated once", async ({
  page,
}) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Answer after a problem"));
  await page.goto(FRAME);
  const panel = region(page, "Answer after a problem");
  const sentence = "Something is still missing: finish your choices to see the numbers.";
  await advanceUntilAttached(page, panel.getByText(sentence));
  await scriptClick(page, "Open the sample answer");
  await advanceUntilAttached(page, panel.getByText("Numbers updated"));

  expect(spoken(await statusHistory(page))).toEqual([sentence, "Numbers updated"]);
});

test("a failure, then Retry that answers: nothing is said until it answers, then Numbers updated once", async ({
  page,
}) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Answer that fails once"));
  await page.goto(FRAME);
  const panel = region(page, "Answer that fails once");
  const failed = "The numbers could not be worked out.";
  await advanceUntilAttached(page, panel.getByText(failed));
  await scriptClick(page, "Let the sample answer work");
  await panel.getByRole("button", { name: "Retry", exact: true }).click();
  await advanceUntilAttached(page, panel.getByText("Numbers updated"));

  expect(spoken(await statusHistory(page))).toEqual([failed, "Numbers updated"]);
});

test("a problem, an answer, a problem, then back to the very same question: each answer is said once", async ({
  page,
}) => {
  await pauseClock(page);
  await page.addInitScript(RECORD_STATUS("Answer after a problem"));
  await page.goto(FRAME);
  const panel = region(page, "Answer after a problem");
  const sentence = "Something is still missing: finish your choices to see the numbers.";
  await advanceUntilAttached(page, panel.getByText(sentence));
  await scriptClick(page, "Open the sample answer");
  await advanceUntilAttached(page, panel.getByText("Numbers updated"));
  await scriptClick(page, "Shut the sample answer");
  await advanceUntilAttached(page, panel.getByText(sentence));
  await scriptClick(page, "Open the sample answer");
  await advance(page, 2000);

  expect(spoken(await statusHistory(page))).toEqual([
    sentence,
    "Numbers updated",
    sentence,
    "Numbers updated",
  ]);
});

test("the loading text appears only after 150 ms, not at once", async ({ page }) => {
  await page.addInitScript(TIME_LOADING);
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Working out the numbers")).toBeVisible();
  const gap = await page.evaluate(
    () =>
      (window as Window & { __loadingAt?: number | null; __panelAt?: number | null }).__loadingAt! -
      (window as Window & { __panelAt?: number | null }).__panelAt!,
  );
  expect(gap).toBeGreaterThanOrEqual(140);
});

test("focus on a control inside an answer survives a new question", async ({ page }) => {
  await page.goto(FRAME);
  const answer = region(page, "Team answer");
  await expect(answer.getByText("Net rating")).toBeVisible();
  const detail = answer.getByRole("button", { name: "Show the detail", exact: true });
  await detail.focus();
  await scriptClick(page, CHANGE_FIRST);

  await expect(answer.locator('[aria-busy="true"]')).toBeVisible();
  await expect(answer.getByText("Net rating")).toBeVisible();
  await expect(answer.locator('[aria-busy="true"]')).toHaveCount(0);
  expect(await page.evaluate(() => document.activeElement?.textContent)).toBe("Show the detail");
});

test("a switch to another team does not keep the old team's answer", async ({ page }) => {
  await page.goto(FRAME);
  const answer = region(page, "Team answer");
  await expect(answer.getByText("Net rating")).toBeVisible();
  await page.getByRole("button", { name: "Switch to the next team", exact: true }).click();
  // Nothing of the old team may stand in for the new one: the loading state shows instead.
  await expect(answer.getByText("Working out the numbers")).toBeVisible();
  await expect(answer.getByText("Net rating")).toBeVisible();
});

test("a problem shows its sentence, once, in its status line", async ({ page }) => {
  await page.goto(FRAME);
  const panel = region(page, "Answer with a problem");
  const sentence = "Something is still missing: finish your choices to see the numbers.";
  await expect(panel.getByText(sentence)).toBeVisible();
  await expect(panel.getByRole("status")).toHaveCount(1);
  await expect(panel.getByRole("status")).toHaveText(sentence);
});

test("a failing answer names the failure and offers Retry", async ({ page }) => {
  await page.goto(FRAME);
  const answer = region(page, "Answer that fails");
  await expect(answer.getByText("The numbers could not be worked out.")).toBeVisible();
  await expect(answer.getByRole("button", { name: "Retry", exact: true })).toBeVisible();
});

test("an answer before it is asked says what to do first", async ({ page }) => {
  await page.goto(FRAME);
  await expect(
    region(page, "Answer before it is asked").getByText("Choose a team to see the numbers."),
  ).toBeVisible();
});

test("data that fails at first shows Retry, and Retry loads it", async ({ page }) => {
  await page.goto(FRAME);
  const data = region(page, "Data that fails at first");
  await expect(data.getByText("The data did not load", { exact: true })).toBeVisible();
  await expect(data.getByText("Check your connection and try again.", { exact: true })).toBeVisible();
  await data.getByRole("button", { name: "Retry", exact: true }).click();
  await expect(data.getByText(/^\d+ players in the sample\.$/)).toBeVisible();
});

test("the loading state of a panel is plain: no box, border or background of its own", async ({
  page,
}) => {
  await page.goto(FRAME);
  const loading = region(page, "Data that fails at first").locator('[data-plain="true"]');
  await expect(loading).toBeVisible();
  await expect(loading).toHaveCSS("border-top-width", "0px");
  await expect(loading).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
  await expect(loading).toHaveCSS("padding-top", "0px");
});

test("Copy link copies the address and says so", async ({ page, context, baseURL }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: baseURL });
  await page.goto(FRAME);
  await page.getByRole("button", { name: CHANGE_FIRST, exact: true }).click();
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  await expect(page.getByRole("button", { name: "Link copied", exact: true })).toBeVisible();
  await expect(page.getByRole("status").filter({ hasText: "Link copied" })).toBeAttached();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(page.url());
});

test("Copy link copies the state on screen, even a change made the instant before", async ({
  page,
  context,
  baseURL,
}) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: baseURL });
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  await scriptClick(page, CHANGE_FIRST);
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  await expect(page.getByRole("button", { name: "Link copied", exact: true })).toBeVisible();
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  expect(new URL(copied).search).toMatch(/t=\d+/);
});

test("Link copied goes back to Copy link after two seconds", async ({ page, context, baseURL }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: baseURL });
  await page.goto(FRAME);
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  await expect(page.getByRole("button", { name: "Link copied", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Copy link", exact: true })).toBeVisible({
    timeout: 4000,
  });
});

test("a refused clipboard says so under the button, and the button keeps its height", async ({
  page,
}) => {
  // Chromium allows a copy from a click, so the refusal is made by the browser API itself.
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: () => Promise.reject(new Error("refused")) },
      configurable: true,
    });
  });
  await page.goto(FRAME);
  const button = page.getByRole("button", { name: "Copy link", exact: true });
  const before = await button.boundingBox();
  await button.click();
  await expect(
    page.getByText("Copy the address from your browser's address bar.", { exact: true }),
  ).toBeVisible();
  const after = await button.boundingBox();
  expect(after?.height).toBe(before?.height);
});

test("on a phone the copy button fills the row when it is alone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const box = await page.getByRole("button", { name: "Copy link", exact: true }).boundingBox();
  expect(box?.width).toBeGreaterThan(300);
});

test("the link to the answer page sits 16 px above the first panel", async ({ page }) => {
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  // The gap is measured from the paragraph that holds the link: its box, not the text inside it.
  const paragraph = await page
    .getByRole("link", { name: "Answer hook test page", exact: true })
    .locator("xpath=..")
    .boundingBox();
  const panel = await region(page, "Team").boundingBox();
  const gap = (panel?.y ?? 0) - ((paragraph?.y ?? 0) + (paragraph?.height ?? 0));
  expect(gap).toBeGreaterThanOrEqual(15);
  expect(gap).toBeLessThanOrEqual(17);
});

test("Retry keeps to the width of its words in a wide panel, not the whole panel", async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 900 });
  await page.goto(FRAME);
  const panel = region(page, "Answer that fails");
  const panelBox = await panel.boundingBox();
  const retryBox = await panel.getByRole("button", { name: "Retry", exact: true }).boundingBox();
  expect(retryBox?.width ?? 0).toBeLessThan((panelBox?.width ?? 0) / 2);
});

test("a problem's first line starts at the panel's padding, with no gap above it", async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 900 });
  await page.goto(FRAME);
  const panel = region(page, "Answer with a problem");
  const sentence = "Something is still missing: finish your choices to see the numbers.";
  await expect(panel.getByText(sentence)).toBeVisible();
  const panelBox = await panel.boundingBox();
  const textBox = await panel.getByText(sentence).boundingBox();
  // The panel's own border and padding are the only space above its first line.
  const inset = await panel.evaluate((el) => {
    const style = getComputedStyle(el);
    return parseFloat(style.borderTopWidth) + parseFloat(style.paddingTop);
  });
  expect((textBox?.y ?? 0) - (panelBox?.y ?? 0)).toBeCloseTo(inset, 0);
});

test("the two links of the test page sit in one row with a gap, not joined by a dot", async ({
  page,
}) => {
  await page.goto(FRAME);
  const link = page.getByRole("link", { name: "Answer hook test page", exact: true });
  const row = link.locator("xpath=..");
  await expect(row).toHaveCSS("display", "flex");
  const columnGap = await row.evaluate((el) => parseFloat(getComputedStyle(el).columnGap));
  expect(columnGap).toBeGreaterThanOrEqual(12);
  expect(await row.textContent()).not.toContain("·");
});

test("the frame test page is kept out of search engines and is titled", async ({ page }) => {
  await page.goto(FRAME);
  await expect(page).toHaveTitle(/^Shared frame test page/);
  await expect(page.locator('meta[name="robots"]')).toHaveAttribute("content", /noindex/);
});

test("the frame test page logs no hydration error and no console error", async ({ page }) => {
  const problems: string[] = [];
  const missing: string[] = [];
  page.on("pageerror", (error) => problems.push(`pageerror: ${error.message}`));
  page.on("response", (response) => {
    if (response.status() === 404) missing.push(new URL(response.url()).pathname);
  });
  page.on("console", (message) => {
    // A 404 is also logged as a console error; those are checked below, against the page's links.
    if (message.type() === "error" && !message.text().startsWith("Failed to load resource")) {
      problems.push(`console: ${message.text()}`);
    }
  });
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  const linked = await page.locator("a[href]").evaluateAll((links) =>
    links.map((a) => new URL((a as HTMLAnchorElement).href).pathname),
  );
  // The shell's navigation links to pages this build does not have yet; a 404 for anything else fails.
  expect(missing.filter((path) => !linked.includes(path))).toEqual([]);
  expect(problems).toEqual([]);
});

for (const scheme of ["light", "dark"] as const) {
  test(`the frame test page passes axe in ${scheme}`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto(FRAME);
    await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
    const results = await new AxeBuilder({ page }).analyze();
    expect(results.violations).toEqual([]);
  });
}

test("the frame test page has no sideways scroll at 320px", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto(FRAME);
  await expect(region(page, "Team answer").getByText("Net rating")).toBeVisible();
  await expectNoSidewaysScroll(page);
});
