import { type Page, expect, test } from "@playwright/test";

import type { PlayersFile, TeamsFile } from "../../../lib/data/types";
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
async function chooseTeam(page: Page, name: RegExp): Promise<void> {
  await page.getByRole("button", { name: "Choose team" }).first().click();
  await page.getByRole("option", { name }).click();
  await page.waitForTimeout(500);
}

/** Sends one player from a team's own list, through its "Send a player" dialog. */
async function sendPlayer(page: Page, index: number, name: RegExp): Promise<void> {
  await page.getByRole("button", { name: "Send a player" }).nth(index).click();
  await page.getByRole("option", { name }).click();
  await page.waitForTimeout(1200);
}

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
  await chooseTeam(page, /^Atlanta Hawks/);
  await chooseTeam(page, /^Washington Wizards/);
  await sendPlayer(page, 0, /^Jalen Johnson/);
  await sendPlayer(page, 1, /^Bub Carrington/);
  await expect.poll(() => changeOf(page, "Atlanta"), { timeout: 5000 }).toBe(
    await expectedChange(state, "a"),
  );
  expect(await changeOf(page, "Washington")).toBe(await expectedChange(state, "b"));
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
  await chooseTeam(page, /^Atlanta Hawks/);
  await chooseTeam(page, /^Washington Wizards/);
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
  await chooseTeam(page, /^Atlanta Hawks/);
  await chooseTeam(page, /^Washington Wizards/);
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
