import { type Page, expect, test } from "@playwright/test";

import type { SeasonFile } from "../../../lib/data/types";
import { expectNoSidewaysScroll } from "../helpers";

import {
  REAL_DATA_SKIP,
  escapeRegExp,
  expectCleanText,
  nameStart,
  realFile,
  watchPage,
} from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

// Team seasons from 1996-97 (the export's first season for teams) and the 1998-99 season of 50 games.
// Every expected number is read from the export; the ids are the franchises' own.
const CHICAGO = 1610612741;
const VANCOUVER = 1610612763;
const MEMPHIS = 1610612763;
const NEW_ORLEANS = 1610612740;
const BOSTON = 1610612738;

function seasonFile(season: string): SeasonFile {
  return JSON.parse(realFile(`seasons/${season}.json`)) as SeasonFile;
}

function teamIn(season: string, id: number) {
  const team = seasonFile(season).teams.find((t) => t.id === id);
  if (team === undefined)
    throw new Error(`no team ${id} in ${season} in the real export`);
  return team;
}

/** Games each team plays in a season, from the game list: every game has two teams. */
function gamesPerTeam(season: string): number {
  const file = seasonFile(season);
  return (2 * file.games.length) / file.teams.length;
}

test("Chicago 1996-97 opens in the Team builder with its own city and year", async ({
  page,
}) => {
  const team = teamIn("1996-97", CHICAGO);
  const watch = watchPage(page);
  await page.goto(`/?t=${CHICAGO}&y=1996-97`);
  await expect(
    page.getByRole("heading", {
      level: 1,
      name: `${team.city}, 1996-97`,
      exact: true,
    }),
  ).toBeVisible({
    timeout: 5000,
  });
  await expectNoSidewaysScroll(page);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("the picker names Vancouver 1996-97 by its own name, and Memphis in a later year", async ({
  page,
}) => {
  const vancouver = teamIn("1996-97", VANCOUVER);
  const memphis = teamIn("2019-20", MEMPHIS);
  const watch = watchPage(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Change team", exact: true }).click();
  await page.getByRole("combobox", { name: "Season" }).selectOption("1996-97");
  await page
    .getByRole("option", {
      name: nameStart(`${vancouver.city} ${vancouver.name}`),
    })
    .click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(
    page.getByRole("heading", {
      level: 1,
      name: `${vancouver.city}, 1996-97`,
      exact: true,
    }),
  ).toBeVisible({
    timeout: 5000,
  });
  await page.getByRole("button", { name: "Change team", exact: true }).click();
  await page.getByRole("combobox", { name: "Season" }).selectOption("2019-20");
  await page
    .getByRole("option", { name: nameStart(`${memphis.city} ${memphis.name}`) })
    .click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(
    page.getByRole("heading", {
      level: 1,
      name: `${memphis.city}, 2019-20`,
      exact: true,
    }),
  ).toBeVisible({
    timeout: 5000,
  });
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a game between Chicago and Vancouver, both 1996-97, is played and Chicago at home is the favourite", async ({
  page,
}) => {
  const home = teamIn("1996-97", CHICAGO);
  const watch = watchPage(page);
  await page.goto(
    `/simulator/?h=${CHICAGO}&hy=1996-97&a=${VANCOUVER}&ay=1996-97`,
  );
  await page
    .getByRole("button", { name: "Play 2,000 games", exact: true })
    .first()
    .click();
  await expect(
    page.getByRole("button", { name: "New games", exact: true }),
  ).toBeVisible({ timeout: 20000 });
  const text = await page.locator("body").innerText();
  const share = (label: string): number => {
    const match = new RegExp(
      `${escapeRegExp(label)} win chance\\s+(\\d+)%`,
    ).exec(text);
    if (match === null)
      throw new Error(`the simulator shows no win chance for ${label}`);
    return Number(match[1]);
  };
  // The page shows the win chance of the home side only. Chicago has the far better real record.
  const homeShare = share(home.city);
  expect(homeShare).toBeGreaterThan(50);
  await expectNoSidewaysScroll(page);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("the season simulator plays 1996-97 with 15 and 14 teams, and 1998-99 with 50 games", async ({
  page,
}) => {
  const watch = watchPage(page);
  const east = page.getByRole("region", {
    name: "Eastern conference standings",
  });
  const west = page.getByRole("region", {
    name: "Western conference standings",
  });
  const eastCount = seasonFile("1996-97").teams.filter(
    (t) => t.conf === "East",
  ).length;
  const westCount = seasonFile("1996-97").teams.filter(
    (t) => t.conf === "West",
  ).length;

  await page.goto(`/season/?t=${BOSTON}&y=2026-27&in=1996-97&r=${CHICAGO}`);
  await page
    .getByRole("button", { name: "Play 2,000 seasons", exact: true })
    .click();
  await expect(east).toBeVisible({ timeout: 20000 });
  await expect(east.locator("tbody tr")).toHaveCount(eastCount);
  await expect(west.locator("tbody tr")).toHaveCount(westCount);
  await expectNoSidewaysScroll(page);

  const games = gamesPerTeam("1998-99");
  await page.goto(`/season/?t=${BOSTON}&y=2026-27&in=1998-99&r=${CHICAGO}`);
  await page
    .getByRole("button", { name: "Play 2,000 seasons", exact: true })
    .click();
  await expect(
    page.getByText(`Plays ${games} regular-season games.`, { exact: true }),
  ).toBeVisible({
    timeout: 20000,
  });
  // The first cell of each standings row is the average wins, which cannot pass the games played.
  const averages = await page
    .getByRole("region", { name: /conference standings$/ })
    .locator("tbody tr td:first-of-type")
    .allInnerTexts();
  expect(averages).toHaveLength(seasonFile("1998-99").teams.length);
  for (const cell of averages) expect(Number(cell)).toBeLessThanOrEqual(games);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

test("a team that did not exist in the year is named, and the first team of the year replaces it", async ({
  page,
}) => {
  const wanted = teamIn("2026-27", NEW_ORLEANS);
  // The first team of the season file replaces it, so its name comes from the export.
  const first = seasonFile("1996-97").teams[0];
  if (first === undefined) throw new Error("the 1996-97 season file has no teams");
  const replacing = `${first.city} ${first.name}`;
  const watch = watchPage(page);
  await page.goto(`/season/?t=${BOSTON}&y=2026-27&in=1996-97&r=${NEW_ORLEANS}`);
  const note = page.getByText(
    new RegExp(
      `${escapeRegExp(wanted.city)} .* did not play in 1996-97, so ${escapeRegExp(replacing)} is the team it replaces\\.`,
    ),
  );
  await expect(note).toBeVisible({ timeout: 5000 });
  await expectNoSidewaysScroll(page);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

// The sentence the pages add when a team or season is 1996-97, whose play-by-play is partial.
const PARTIAL_LINE =
  "Some 1996-97 games have no play-by-play, so the minutes come from the games that do.";

/** How many times the partial-play sentence is on the page, as the visitor reads the text. */
async function partialLineCount(page: Page): Promise<number> {
  const text = await page.locator("body").innerText();
  return text.split(PARTIAL_LINE).length - 1;
}

test("the 1996-97 play-by-play sentence shows once for a 1996-97 team on three pages, and not for 1998-99", async ({
  page,
}) => {
  const team = teamIn("1996-97", CHICAGO);
  const watch = watchPage(page);

  // Team builder: the note under the projected rating names the season's partial play-by-play.
  await page.goto(`/?t=${CHICAGO}&y=1996-97`);
  await expect(
    page.getByRole("heading", { level: 1, name: `${team.city}, 1996-97`, exact: true }),
  ).toBeVisible({ timeout: 5000 });
  expect(await partialLineCount(page)).toBe(1);

  // Simulator: after a game is played, with both sides from 1996-97.
  await page.goto(`/simulator/?h=${CHICAGO}&hy=1996-97&a=${VANCOUVER}&ay=1996-97`);
  await page.getByRole("button", { name: "Play 2,000 games", exact: true }).first().click();
  await expect(page.getByRole("button", { name: "New games", exact: true })).toBeVisible({
    timeout: 20000,
  });
  expect(await partialLineCount(page)).toBe(1);

  // Season simulator: after a season is played with 1996-97 as the season in play.
  await page.goto(`/season/?t=${BOSTON}&y=2026-27&in=1996-97&r=${CHICAGO}`);
  await page.getByRole("button", { name: "Play 2,000 seasons", exact: true }).click();
  await expect(
    page.getByRole("region", { name: "Eastern conference standings" }),
  ).toBeVisible({ timeout: 20000 });
  expect(await partialLineCount(page)).toBe(1);

  // Another season has no partial play-by-play, so the sentence is absent on the same pages.
  await page.goto(`/?t=${CHICAGO}&y=1998-99`);
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible({ timeout: 5000 });
  expect(await partialLineCount(page)).toBe(0);
  await page.goto(`/season/?t=${BOSTON}&y=2026-27&in=1998-99&r=${CHICAGO}`);
  await page.getByRole("button", { name: "Play 2,000 seasons", exact: true }).click();
  await expect(
    page.getByRole("region", { name: "Eastern conference standings" }),
  ).toBeVisible({ timeout: 20000 });
  expect(await partialLineCount(page)).toBe(0);

  expect(watch.problems()).toEqual([]);
});
