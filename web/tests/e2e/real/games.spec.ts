import { type Page, expect, test } from "@playwright/test";

import { firstVisitTeams } from "../../../components/pages/games/firstVisit";
import type { FieldFile, PlayersFile, TeamsFile } from "../../../lib/data/types";
import type { TradeState } from "../../../lib/state/url";
import { REAL_DATA_SKIP, expectCleanText, realEngine, realFile, signed, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

const TEAMS = JSON.parse(realFile("teams.json")) as TeamsFile;
const PLAYERS = JSON.parse(realFile("players.json")) as PlayersFile;

/** The id of a team in the 2025-26 export, by its abbreviation. */
function teamId(abbr: string): number {
  const team = TEAMS.teams.find((t) => t.abbr === abbr);
  if (team === undefined) throw new Error(`no team ${abbr} in the real export`);
  return team.id;
}

/** The id of a player in the real export, by his full name. */
function playerId(name: string): number {
  const player = PLAYERS.players.find((p) => p.name === name);
  if (player === undefined) throw new Error(`no player ${name} in the real export`);
  return player.id;
}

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

/** Chooses a team in the trade lab's team chooser, by its full name. A chosen team's button is renamed, so the first "Choose team" left is the next empty side. */
async function chooseTeam(page: Page, side: number, name: RegExp): Promise<void> {
  // A first visit opens with two teams, so the buttons say "Change team" as well as "Choose team".
  await page.getByRole("button", { name: /^(Choose|Change) team$/ }).nth(side).click();
  await page.getByRole("option", { name }).click();
  await page.waitForTimeout(500);
}

/** Sends one player from a team's own list, through its "Send a player" dialog. */
async function sendPlayer(page: Page, index: number, name: RegExp): Promise<void> {
  await page.getByRole("button", { name: "Send a player" }).nth(index).click();
  await page.getByRole("option", { name }).click();
  await page.waitForTimeout(1200);
}

test("the trade lab on a first visit opens with the two first-visit teams and a bare address", async ({
  page,
}) => {
  const field = JSON.parse(realFile("field.json")) as FieldFile;
  const defaults = firstVisitTeams(field, TEAMS);
  expect(defaults).not.toBeNull();
  const watch = watchPage(page);
  await page.goto("/trade/");
  await expect(page.getByText("Tap a player to send them to the other team.")).toBeVisible({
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
    aOut: [playerId("Jalen Johnson")],
    bOut: [playerId("Bub Carrington")],
    minutes: [],
  };
  const watch = watchPage(page);
  await page.goto("/trade/");
  await chooseTeam(page, 0, /^Atlanta Hawks/);
  await chooseTeam(page, 1, /^Washington Wizards/);
  await sendPlayer(page, 0, /^Jalen Johnson/);
  await sendPlayer(page, 1, /^Bub Carrington/);
  await expect.poll(() => changeOf(page, "Atlanta"), { timeout: 5000 }).toBe(
    await expectedChange(state, "a"),
  );
  expect(await changeOf(page, "Washington")).toBe(await expectedChange(state, "b"));
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible();
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a two-for-one trade shows the engine's change, and the pair note names the traded players", async ({
  page,
}) => {
  const state: TradeState = {
    a: teamId("ATL"),
    b: teamId("WAS"),
    aOut: [playerId("Jalen Johnson"), playerId("Dyson Daniels")],
    bOut: [playerId("Bub Carrington")],
    minutes: [],
  };
  await page.goto("/trade/");
  await chooseTeam(page, 0, /^Atlanta Hawks/);
  await chooseTeam(page, 1, /^Washington Wizards/);
  await sendPlayer(page, 0, /^Jalen Johnson/);
  await sendPlayer(page, 0, /^Dyson Daniels/);
  await sendPlayer(page, 1, /^Bub Carrington/);
  await expect(page.getByText("Washington has Trae Young", { exact: false })).toBeVisible({
    timeout: 5000,
  });
  await expect(page.getByText("Atlanta has CJ McCollum", { exact: false })).toBeVisible();
  await expect.poll(() => changeOf(page, "Atlanta"), { timeout: 5000 }).toBe(
    await expectedChange(state, "a"),
  );
});

test("the trade link opened in a new page repeats both teams' changes", async ({ page, context }) => {
  await page.goto("/trade/");
  await context.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: new URL(page.url()).origin,
  });
  await chooseTeam(page, 0, /^Atlanta Hawks/);
  await chooseTeam(page, 1, /^Washington Wizards/);
  await sendPlayer(page, 0, /^Jalen Johnson/);
  await sendPlayer(page, 1, /^Bub Carrington/);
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

/** The simulator's result, from its first "wins" line to its chart: shares, margin and seed. */
async function simulatorResult(page: Page): Promise<string> {
  const text = await page.locator("body").innerText();
  const start = text.search(/wins\s+\d+%/);
  const end = start < 0 ? -1 : text.indexOf("Show as table", start);
  if (start < 0 || end < 0) throw new Error("the simulator shows no win shares yet");
  return text.slice(start, end);
}

/** The result once it has both shares; while a run is in progress the old text is still shown. */
async function finishedResult(page: Page): Promise<string> {
  const result = await simulatorResult(page).catch(() => "");
  return sharesOf(result).length === 2 ? result : "";
}

/** The two win shares, as whole percents, from the "wins" lines (the range in the text is not a share). */
function sharesOf(result: string): number[] {
  return [...result.matchAll(/wins\s+(\d+)%/g)].map((match) => Number(match[1]));
}

const PLAY = { name: "Play 2,000 games", exact: true } as const;

test("the simulator's win shares add up to 100% and show a result within 5 s", async ({
  page,
}) => {
  const watch = watchPage(page);
  await page.goto("/simulator/");
  const started = Date.now();
  await page.getByRole("button", PLAY).click();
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
  await page.getByRole("button", PLAY).click();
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
  const watch = watchPage(page);
  await page.goto("/simulator/");
  await page.getByRole("button", PLAY).click();
  await page.goto("/");
  await expect(page.getByRole("button", { name: "Undo", exact: true }).first()).toBeVisible({
    timeout: 5000,
  });
  // A worker chunk still loading when we leave is cut off by the navigation itself (ERR_ABORTED);
  // that is not an error of the page. Any other failure is.
  expect(watch.problems().filter((problem) => !problem.includes("ERR_ABORTED"))).toEqual([]);
});
