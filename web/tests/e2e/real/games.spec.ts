import { type Page, expect, test } from "@playwright/test";

import { firstVisitTeams } from "../../../components/pages/games/firstVisit";
import type { FieldFile, TeamsFile } from "../../../lib/data/types";
import type { TradeState } from "../../../lib/state/url";
import {
  REAL_DATA_SKIP,
  expectCleanText,
  nameStart,
  playerNameOf,
  realEngine,
  realFile,
  rosterPlayerId,
  signed,
  watchPage,
} from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

// The export is read inside the functions, not at module load: with no export, the specs must
// still load and list, and then skip (REAL_DATA_SKIP), instead of failing the whole run.

/** The id of a team in the export, by its abbreviation. */
function teamId(abbr: string): number {
  const teams = JSON.parse(realFile("teams.json")) as TeamsFile;
  const team = teams.teams.find((t) => t.abbr === abbr);
  if (team === undefined) throw new Error(`no team ${abbr} in the real export`);
  return team.id;
}

/** The id of a player in the real export, by his full name. */
/** The team's change in net rating as the trade lab writes it, from its own region. */
async function changeOf(page: Page, team: string): Promise<string> {
  const text = await page.getByRole("region", { name: `${team} after the trade` }).innerText();
  const match = /Change in net rating[\s\S]*?([+−]\d+\.\d)/.exec(text);
  if (match === null) throw new Error(`no change figure in ${JSON.stringify(text.slice(0, 120))}`);
  return match[1] ?? "";
}

/** The engine's answer for a trade, worked out from the real files and shown as the page writes it. */
async function expectedChange(state: TradeState, side: "a" | "b"): Promise<string> {
  const answer = await realEngine().trade(state, new AbortController().signal);
  if (!answer.ok) throw new Error(`the engine gave a problem: ${JSON.stringify(answer.problem)}`);
  return signed(answer.value[side].change.net.point);
}

/**
 * Chooses a team for one side of the trade lab, by its full name. A first visit opens with two
 * teams, so the button may say "Change team"; the wait is for that side to show the chosen name.
 */
async function chooseTeam(page: Page, side: number, name: RegExp, shown: string): Promise<void> {
  await page.getByRole("button", { name: /^(Choose|Change) team$/ }).nth(side).click();
  await page.getByRole("option", { name }).click();
  await expect(page.getByRole("heading", { level: 2, name: shown, exact: true })).toBeVisible();
}

/** Sends one player from a team's own list, through its "Send a player" dialog. */
async function sendPlayer(page: Page, index: number, name: RegExp): Promise<void> {
  await page.getByRole("button", { name: "Send a player" }).nth(index).click();
  await page.getByRole("option", { name }).click();
  await expect(page.getByRole("option", { name })).toBeHidden();
}

test("the trade lab on a first visit opens with the two first-visit teams and a bare address", async ({
  page,
}) => {
  const field = JSON.parse(realFile("field.json")) as FieldFile;
  const defaults = firstVisitTeams(field, JSON.parse(realFile("teams.json")) as TeamsFile);
  expect(defaults).not.toBeNull();
  const watch = watchPage(page);
  await page.goto("/trade/");
  await expect(page.getByText("Tap or drag a player into the middle.")).toBeVisible({
    timeout: 5000,
  });
  await expect(page.getByRole("button", { name: "Change team" })).toHaveCount(2);
  await expect(page.getByText("Choose two teams, then tap a player.")).toHaveCount(0);
  await expect(page.getByText("Choose both teams first.")).toHaveCount(0);
  expect(new URL(page.url()).search).toBe("");
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a one-for-one trade shows each team's change, which is the engine's own", async ({
  page,
}) => {
  const state: TradeState = {
    a: teamId("ATL"),
    b: teamId("WAS"),
    aOut: [rosterPlayerId("ATL", 0)],
    bOut: [rosterPlayerId("WAS", 0)],
    minutes: [],
  };
  const watch = watchPage(page);
  await page.goto("/trade/");
  await chooseTeam(page, 0, /^Atlanta Hawks/, "Atlanta");
  await chooseTeam(page, 1, /^Washington Wizards/, "Washington");
  await sendPlayer(page, 0, nameStart(playerNameOf(rosterPlayerId("ATL", 0))));
  await sendPlayer(page, 1, nameStart(playerNameOf(rosterPlayerId("WAS", 0))));
  await expect.poll(() => changeOf(page, "Atlanta"), { timeout: 5000 }).toBe(
    await expectedChange(state, "a"),
  );
  expect(await changeOf(page, "Washington")).toBe(await expectedChange(state, "b"));
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible();
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a two-for-one trade shows the engine's change, and no shared-player note, as no one is on both rosters", async ({
  page,
}) => {
  const state: TradeState = {
    a: teamId("ATL"),
    b: teamId("WAS"),
    aOut: [rosterPlayerId("ATL", 0), rosterPlayerId("ATL", 1)],
    bOut: [rosterPlayerId("WAS", 0)],
    minutes: [],
  };
  await page.goto("/trade/");
  await chooseTeam(page, 0, /^Atlanta Hawks/, "Atlanta");
  await chooseTeam(page, 1, /^Washington Wizards/, "Washington");
  await sendPlayer(page, 0, nameStart(playerNameOf(rosterPlayerId("ATL", 0))));
  await sendPlayer(page, 0, nameStart(playerNameOf(rosterPlayerId("ATL", 1))));
  await sendPlayer(page, 1, nameStart(playerNameOf(rosterPlayerId("WAS", 0))));
  await expect.poll(() => changeOf(page, "Atlanta"), { timeout: 5000 }).toBe(
    await expectedChange(state, "a"),
  );
  // The answer has arrived, so the note would be on screen by now if it were going to appear: no
  // player is on both 2026-27 rosters, so the pair note with the shared players does not appear.
  await expect(page.getByText("played for both teams", { exact: false })).toHaveCount(0);
});

test("the trade link opened in a new page repeats both teams' changes", async ({ page, context }) => {
  await page.goto("/trade/");
  await context.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: new URL(page.url()).origin,
  });
  await chooseTeam(page, 0, /^Atlanta Hawks/, "Atlanta");
  await chooseTeam(page, 1, /^Washington Wizards/, "Washington");
  await sendPlayer(page, 0, nameStart(playerNameOf(rosterPlayerId("ATL", 0))));
  await sendPlayer(page, 1, nameStart(playerNameOf(rosterPlayerId("WAS", 0))));
  await expect.poll(() => changeOf(page, "Atlanta"), { timeout: 5000 }).not.toBe("");
  const atlanta = await changeOf(page, "Atlanta");
  const washington = await changeOf(page, "Washington");
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  const second = await context.newPage();
  await second.goto(link);
  await expect.poll(() => changeOf(second, "Atlanta"), { timeout: 5000 }).toBe(atlanta);
  expect(await changeOf(second, "Washington")).toBe(washington);
  await second.close();
});

/** The simulator's result, from its "win chance" line to its chart: shares, margin and seed. */
async function simulatorResult(page: Page): Promise<string> {
  const text = await page.locator("body").innerText();
  const start = text.search(/win chance\s+\d+%/);
  const end = start < 0 ? -1 : text.indexOf("Show as table", start);
  if (start < 0 || end < 0) throw new Error("the simulator shows no win shares yet");
  return text.slice(start, end);
}

/** The result once it has both shares; while a run is in progress the old text is still shown. */
async function finishedResult(page: Page): Promise<string> {
  const result = await simulatorResult(page).catch(() => "");
  return sharesOf(result).length === 2 ? result : "";
}

/** The two win shares, as whole percents, from the "win chance" and "wins" lines (the range in the text is not a share). */
function sharesOf(result: string): number[] {
  return [...result.matchAll(/(?:win chance|wins)\s+(\d+)%/g)].map((match) => Number(match[1]));
}

const PLAY = { name: "Play 2,000 games", exact: true } as const;

test("the simulator's win shares add up to 100% and show a result within 5 s", async ({
  page,
}) => {
  const watch = watchPage(page);
  await page.goto("/simulator/");
  const started = Date.now();
  await page.getByRole("button", PLAY).first().click();
  await expect(page.getByRole("button", { name: "New games", exact: true })).toBeVisible({
    timeout: 5000,
  });
  expect(Date.now() - started).toBeLessThan(5000);
  const shares = sharesOf(await simulatorResult(page));
  expect(shares.length).toBe(2);
  expect(shares.reduce((sum, share) => sum + share, 0)).toBe(100);
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible();
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("the simulator's link repeats the same result, and New games changes it", async ({
  page,
  context,
}) => {
  await page.goto("/simulator/");
  await context.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: new URL(page.url()).origin,
  });
  await page.getByRole("button", PLAY).first().click();
  await expect(page.getByRole("button", { name: "New games", exact: true })).toBeVisible({
    timeout: 5000,
  });
  await expect.poll(() => finishedResult(page), { timeout: 5000 }).not.toBe("");
  const first = await finishedResult(page);
  // New games moves the seed away from the default, so a link that dropped the seed would show
  // the games of seed 42 and fail here.
  await page.getByRole("button", { name: "New games", exact: true }).click();
  await expect
    .poll(async () => {
      const current = await finishedResult(page);
      return current !== "" && current !== first;
    }, { timeout: 5000 })
    .toBe(true);
  const result = await finishedResult(page);
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  const second = await context.newPage();
  await second.goto(link);
  await expect(second.getByRole("button", { name: "New games", exact: true })).toBeVisible({
    timeout: 5000,
  });
  await expect.poll(() => finishedResult(second), { timeout: 5000 }).toBe(result);
  await second.close();
});

test("leaving the simulator during a run gives no error", async ({ page }) => {
  // units.json is held until the page has been left, so a run is still waiting on it when the
  // navigation happens. Whatever the late answer does, the page we went to must show no error.
  let release: () => void = () => undefined;
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  const held = { asked: false };
  await page.route(/\/data\/units\.json/, async (route) => {
    held.asked = true;
    await released;
    await route.continue();
  });
  const watch = watchPage(page);
  await page.goto("/simulator/");
  await page.getByRole("button", PLAY).first().click();
  await expect.poll(() => held.asked, { timeout: 5000 }).toBe(true);
  await page
    .getByRole("navigation", { name: "Tools" })
    .getByRole("link", { name: "Team builder", exact: true })
    .click();
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible({ timeout: 5000 });
  release();
  await expect(page.getByRole("button", { name: "Undo", exact: true }).first()).toBeVisible({
    timeout: 5000,
  });
  // A worker chunk still loading when we leave is cut off by the navigation itself (ERR_ABORTED);
  // that is not an error of the page. Any other failure is.
  expect(watch.problems().filter((problem) => !problem.includes("ERR_ABORTED"))).toEqual([]);
});
