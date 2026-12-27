import { gzipSync } from "node:zlib";

import AxeBuilder from "@axe-core/playwright";
import { type Browser, type Page, expect, test } from "@playwright/test";

import { floorIds } from "../../../components/pages/team/rosterState";
import { tierWords } from "../../../components/ui/words";
import { firstVisit, loadOpening, loadTeamFiles, openingTeam } from "../../../components/pages/team/teamFiles";
import { expectNoSidewaysScroll } from "../helpers";
import type { Meta, SeasonIndex, TeamsFile, Tier } from "../../../lib/data/types";
import { encodeSwap, encodeTrade } from "../../../lib/state/url";
import {
  REAL_DATA_SKIP,
  escapeRegExp,
  expectCleanText,
  freePlayerId,
  nameStart,
  playerNameOf,
  realEngine,
  realFile,
  realLoaders,
  rosterPlayerId,
  signed,
  watchPage,
} from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/**
 * A player on the roster the team builder opens with: its third-largest minutes, a rotation player
 * rather than the star. Read from the export, so a new export or a new roster changes the name.
 */
async function openedRotationPlayer(): Promise<string> {
  const loaders = realLoaders();
  const files = await loadTeamFiles({ data: loaders, engine: realEngine() });
  const opened = firstVisit(files);
  const team = files.teams.teams.find((t) => t.id === opened?.teamId);
  if (team === undefined) throw new Error("the team builder opens with no team in the export");
  const slot = [...team.roster].sort((a, b) => b.minutes - a.minutes)[2];
  const player = files.players.players.find((p) => p.id === slot?.playerId);
  if (player === undefined) throw new Error("the opened roster has fewer than three players");
  return player.name;
}

/**
 * The best-rated player of the team the swap page opens with: the highest offence plus defence in
 * players.json, among the players with both numbers. Read from the export, so a new export names
 * someone else.
 */
async function openedBestPlayer(): Promise<string> {
  const loaders = realLoaders();
  const files = await loadTeamFiles({ data: loaders, engine: realEngine() });
  const team = openingTeam(files, null);
  if (team === undefined) throw new Error("the swap page opens with no team in the export");
  const rated = team.roster.flatMap((slot) => {
    const player = files.players.players.find((p) => p.id === slot.playerId);
    if (player === undefined || player.o === null || player.d === null) return [];
    return [{ name: player.name, value: player.o + player.d }];
  });
  const best = [...rated].sort((a, b) => b.value - a.value)[0];
  if (best === undefined) throw new Error("the opened roster has no rated player");
  return best.name;
}

/** The team builder's opening number, worked out from the real files through the engine. */
async function expectedOpeningNet(): Promise<string> {
  const loaders = realLoaders();
  const files = await loadTeamFiles({ data: loaders, engine: realEngine() });
  const opening = await loadOpening(files, { team: null, season: null, slots: [], floor: [] }, async (season) => [
    ...(await loaders.loadSeason(season)).teams,
  ]);
  if (opening === undefined) throw new Error("the real export has no team to open");
  const start = opening.roster;
  const answer = await realEngine().team(
    { team: start.team, season: start.season, slots: [...start.slots], floor: floorIds(start) },
    new AbortController().signal,
  );
  if (!answer.ok) throw new Error(`the engine gave a problem: ${JSON.stringify(answer.problem)}`);
  return signed(answer.value.ratings.net.point);
}

test("the team builder opens with the best team and the engine's own net rating", async ({
  page,
}) => {
  const expected = await expectedOpeningNet();
  const watch = watchPage(page);
  await page.goto("/");
  const net = page.getByText(expected, { exact: true }).first();
  await expect(net).toBeVisible({ timeout: 5000 });
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible();
  await expect(page.getByText("Built from play-by-play", { exact: false })).toBeVisible();
  await expectNoSidewaysScroll(page);
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
  const files = watch.requests().filter((url) => url.includes("/data/"));
  expect(new Set(files).size, "a file asked for twice").toBe(files.length);
});

test("the team builder passes axe", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Projected net rating", { exact: false }).first()).toBeVisible({
    timeout: 5000,
  });
  const results = await new AxeBuilder({ page }).analyze();
  expect(results.violations).toEqual([]);
});

/** The net rating a hero figure shows, as the page writes it (the first signed number in it). */
function netOf(text: string): string {
  const match = /[+−]\d+\.\d/.exec(text);
  if (match === null) throw new Error(`no net rating in ${JSON.stringify(text)}`);
  return match[0];
}

/** The hero figure: the team's projected net rating and its interval. */
function heroFigure(page: Page) {
  return page.locator('[data-size="hero"]').first();
}

test("moving minutes changes the number, and Undo brings the old text back", async ({ page }) => {
  const expected = await expectedOpeningNet();
  const name = await openedRotationPlayer();
  await page.goto("/");
  await expect(heroFigure(page)).toContainText(expected, { timeout: 5000 });
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  const slider = page.getByRole("group", { name: `Minutes for ${name}` }).locator("input");
  await slider.focus();
  for (let step = 0; step < 20; step += 1) await slider.press("ArrowRight");
  await expect(heroFigure(page)).not.toContainText(expected, { timeout: 5000 });
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await expect(heroFigure(page)).toContainText(expected, { timeout: 5000 });
});

test("removing a player changes the number, and adding him back changes it again", async ({
  page,
}) => {
  const expected = await expectedOpeningNet();
  const name = await openedRotationPlayer();
  await page.goto("/");
  await expect(heroFigure(page)).toContainText(expected, { timeout: 5000 });
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  await page.getByRole("button", { name: `Remove ${name}`, exact: true }).click();
  await expect(heroFigure(page)).not.toContainText(expected, { timeout: 5000 });
  const removed = await heroFigure(page).innerText();
  await page.getByRole("button", { name: "Done", exact: true }).click();
  await page.getByRole("button", { name: "Add player", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill(name);
  await page.getByRole("option", { name: nameStart(name) }).click();
  await expect(heroFigure(page)).not.toHaveText(removed, { timeout: 5000 });
  await expect(page.getByRole("button", { name: new RegExp(`^${escapeRegExp(name)}, position`) }).first()).toBeVisible();
});

test("the copied link opened in a new page shows the same number", async ({ page, context }) => {
  const expected = await expectedOpeningNet();
  const name = await openedRotationPlayer();
  await page.goto("/");
  await context.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: new URL(page.url()).origin,
  });
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  await page.getByRole("button", { name: `Remove ${name}`, exact: true }).click();
  await page.getByRole("button", { name: "Done", exact: true }).click();
  await expect(heroFigure(page)).not.toContainText(expected, { timeout: 5000 });
  const shown = netOf(await heroFigure(page).innerText());
  await page.getByRole("button", { name: "Copy link", exact: true }).click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  expect(link).toContain("?");
  const second = await context.newPage();
  await second.goto(link);
  await expect(heroFigure(second)).toContainText(shown, { timeout: 5000 });
  await second.close();
});

/** Follows a play link: it opens in a new tab, which is returned once its address is set. */
async function followPlayLink(page: Page, label: string): Promise<Page> {
  const link = page.getByRole("link", { name: `${label} (opens in a new tab)`, exact: true });
  await expect(link).toBeVisible({ timeout: 5000 });
  const [opened] = await Promise.all([page.waitForEvent("popup"), link.click()]);
  await opened.waitForURL(/\/(simulator|season)\//, { waitUntil: "commit" });
  return opened;
}

test("the play links of an edited team open the same players and minutes in both simulators", async ({
  page,
}) => {
  const name = await openedRotationPlayer();
  await page.goto("/");
  await page.getByRole("button", { name: "Change minutes", exact: true }).click();
  const slider = page.getByRole("group", { name: `Minutes for ${name}` }).locator("input");
  await slider.focus();
  for (let step = 0; step < 4; step += 1) await slider.press("ArrowRight");
  await page.getByRole("button", { name: "Done", exact: true }).click();
  // The board writes its address a moment after the change; each link must match that address.
  await expect(page).toHaveURL(/[?&]s=/);
  const board = new URL(page.url()).searchParams;

  const simulator = await followPlayLink(page, "Play this team in the Simulator");
  const sim = new URL(simulator.url());
  expect(sim.pathname).toBe("/simulator/");
  expect(sim.searchParams.get("h")).toBe(board.get("t"));
  expect(sim.searchParams.get("hy")).toBe(board.get("y"));
  expect(sim.searchParams.get("hs")).toBe(board.get("s"));
  await simulator.close();

  const season = await followPlayLink(page, "Play a season with this team");
  const plays = new URL(season.url());
  expect(plays.pathname).toBe("/season/");
  expect(plays.searchParams.get("t")).toBe(board.get("t"));
  expect(plays.searchParams.get("y")).toBe(board.get("y"));
  expect(plays.searchParams.get("s")).toBe(board.get("s"));
  expect(plays.searchParams.get("f")).toBe(board.get("f"));
  expect(plays.searchParams.get("in")).toBe(board.get("y"));
  await season.close();
});

/** A signed number as the pages write it, with a true minus sign, read as a number. */
function signedNumber(text: string): number {
  return Number(text.replace("−", "-"));
}

/** The change region of the swap page, with every space removed (its labels run into the numbers). */
async function changeText(page: Page): Promise<string> {
  const text = await page.getByRole("region", { name: "Change in net rating" }).innerText();
  return text.replace(/\s+/g, "");
}

test("a star swapped for a player from outside the roster lowers the net rating, and swapping back restores it", async ({
  page,
}) => {
  const expected = await expectedOpeningNet();
  const watch = watchPage(page);
  const star = await openedBestPlayer();
  const outsider = playerNameOf(freePlayerId());
  await page.goto("/swap/");
  await page.getByRole("button", { name: new RegExp(`^${escapeRegExp(star)}, position`) }).click();
  await page.getByRole("button", { name: "Choose who comes in", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill(outsider);
  await page.getByRole("option", { name: nameStart(outsider) }).click();
  await expect(page.getByRole("region", { name: "Change in net rating" })).toContainText("−", {
    timeout: 5000,
  });
  const swapped = await changeText(page);
  expect(swapped).toContain(`BeforeLikelyat${expected}`);
  // The star's net rating goes to the outsider's: the net after the swap is lower than before.
  const after = /AfterLikelyat([+−]?\d+\.\d)/.exec(swapped)?.[1];
  expect(after, "the net rating after the swap").toBeDefined();
  expect(signedNumber(after ?? "")).toBeLessThan(signedNumber(expected));
  // The swap is kept, so the outsider is on the floor; he goes out again and the star comes back in.
  await page.getByRole("button", { name: "Keep this swap", exact: true }).click();
  await page.getByRole("button", { name: new RegExp(`^${escapeRegExp(outsider)}, position`) }).click();
  await page.getByRole("button", { name: "Choose who comes in", exact: true }).click();
  await page.getByRole("searchbox", { name: "Search players" }).fill(star);
  await page.getByRole("option", { name: nameStart(star) }).click();
  await expect.poll(() => changeText(page), { timeout: 5000 }).toContain(`AfterLikelyat${expected}`);
  await expect(page.getByText("This is an estimate.", { exact: false })).toBeVisible();
  await expectCleanText(page);
  expect(watch.problems()).toEqual([]);
});

/** The id of a team in the real export, by its abbreviation. */
function teamIdOf(abbr: string): number {
  const teams = JSON.parse(realFile("teams.json")) as TeamsFile;
  const team = teams.teams.find((t) => t.abbr === abbr);
  if (team === undefined) throw new Error(`no team ${abbr} in the real export`);
  return team.id;
}

/**
 * The testing page's summary line: how many comparisons each verdict has. The season simulator's
 * test is one more comparison on the page, with the verdict of seasons/index.json.
 */
function testedSummary(meta: Meta): string {
  const seasonVerdict = (JSON.parse(realFile("seasons/index.json")) as SeasonIndex).test.verdict;
  const count = (verdict: string) =>
    meta.tests.filter((test) => test.verdict === verdict).length +
    (verdict === seasonVerdict ? 1 : 0);
  return `${count("beats")} wins, ${count("ties")} ties, ${count("loses")} losses.`;
}

/** A page of the site, and what its opening checks wait for. */
interface SitePage {
  route: string;
  name: string;
  /** A link with a state that gives the page its answer, for a page whose first visit has none. */
  link?: () => string;
  /** Presses Play, which the simulator needs before it has an answer. */
  play?: boolean;
  /** The name of its Play button, when it is not the simulator's "Play 2,000 games". */
  playName?: string;
  /** The text that shows the page has its answer, written from meta.json. */
  answer: (meta: Meta) => string | RegExp;
  /** The data tiers its "Built from" line names, from meta.json. */
  tiers: (meta: Meta) => readonly Tier[];
}

const ESTIMATE = "This is an estimate.";

/** Every page of the site. Each page's own test checks its answer and its "Built from" line. */
// The Team builder's first visit, the swap and the trade are all on teams.json's season (2026-27),
// whose minutes are box scores, so box scores follow the projection's own tiers.
const PAGES: readonly SitePage[] = [
  { route: "/", name: "Team builder", answer: () => ESTIMATE, tiers: (m) => [...m.provenance.projection.tiers, "box"] },
  {
    route: "/swap/",
    name: "Player swap",
    link: () =>
      `/swap/?${encodeSwap({
        team: teamIdOf("OKC"),
        slots: [],
        out: rosterPlayerId("OKC", 0),
        in: freePlayerId(),
      })}`,
    answer: () => ESTIMATE,
    tiers: (m) => [...m.provenance.projection.tiers, "box"],
  },
  {
    route: "/trade/",
    name: "Trade lab",
    link: () =>
      `/trade/?${encodeTrade({
        a: teamIdOf("ATL"),
        b: teamIdOf("WAS"),
        aOut: [rosterPlayerId("ATL", 0)],
        bOut: [rosterPlayerId("WAS", 0)],
        minutes: [],
      })}`,
    answer: () => ESTIMATE,
    tiers: (m) => [...m.provenance.projection.tiers, "box"],
  },
  {
    route: "/simulator/",
    name: "Simulator",
    play: true,
    answer: () => ESTIMATE,
    tiers: (m) => m.provenance.simulator.tiers,
  },
  {
    route: "/season/",
    name: "Season simulator",
    play: true,
    playName: "Play 2,000 seasons",
    answer: () => /Usually between \d+ and \d+ wins/,
    tiers: (m) => m.provenance.simulator.tiers,
  },
  { route: "/fit/", name: "System fit", answer: () => ESTIMATE, tiers: (m) => m.provenance.fit.tiers },
  { route: "/eras/", name: "Era machine", answer: () => ESTIMATE, tiers: (m) => m.provenance.era.tiers },
  {
    route: "/tested/",
    name: "How it was tested",
    answer: testedSummary,
    tiers: (m) => m.ratings.tiers,
  },
];

for (const target of PAGES) {
  test(`${target.name} opens cleanly on real data, and passes axe`, async ({ page }) => {
    const meta = JSON.parse(realFile("meta.json")) as Meta;
    const watch = watchPage(page);
    await page.goto(target.link?.() ?? target.route);
    if (target.play === true) await page.getByRole("button", playOf(target)).first().click();
    await expect(page.getByText(target.answer(meta), { exact: false }).first()).toBeVisible({
      timeout: 5000,
    });
    await expect(
      page.getByText(`Built from ${tierWords(target.tiers(meta))}.`, { exact: false }).first(),
    ).toBeVisible();
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expectNoSidewaysScroll(page);
    await expectCleanText(page);
    const results = await new AxeBuilder({ page }).analyze();
    expect(results.violations).toEqual([]);
    expect(watch.problems()).toEqual([]);
    const dataFiles = watch.requests().filter((url) => url.includes("/data/"));
    expect(new Set(dataFiles).size, "a data file asked for twice").toBe(dataFiles.length);
  });
}

test("no table scrolls inside its box at any width", async ({ page }) => {
  // A box that scrolls cannot be reached with the keyboard, and hides its last column.
  const tooWide: string[] = [];
  for (const route of ["/", "/fit/", "/eras/", "/tested/"]) {
    await page.goto(route);
    await expect(page.getByRole("table").first()).toBeVisible({ timeout: 5000 });
    for (const width of [320, 390, 600, 740, 768, 900, 1024, 1180, 1360]) {
      await page.setViewportSize({ width, height: 900 });
      const over = await page.evaluate(() =>
        Math.max(0, ...[...document.querySelectorAll("table")].map((t) => {
          const box = t.parentElement;
          return box === null ? 0 : box.scrollWidth - box.clientWidth;
        })),
      );
      if (over > 0) tooWide.push(`${route} at ${width}px by ${over}px`);
    }
  }
  expect(tooWide).toEqual([]);
});

const PLAY = { name: "Play 2,000 games", exact: true } as const;

/** The Play button of a page: the simulator's, or the page's own when it has one. */
function playOf(target: SitePage): { name: string; exact: true } {
  return { name: target.playName ?? PLAY.name, exact: true };
}

/**
 * Bytes a first visit moves over the network, gzipped the way a host would send them. A page with
 * a run (the simulator) is measured after Play, so the files the run loads count too. A body that
 * cannot be read fails the test: counting it as 0 bytes would hide the problem.
 */
async function firstVisitBytes(
  browser: Browser,
  target: SitePage,
  meta: Meta,
): Promise<{ total: number; files: number }> {
  const context = await browser.newContext();
  const page = await context.newPage();
  const sizes: Promise<number>[] = [];
  page.on("response", (response) => {
    sizes.push(response.body().then((body) => gzipSync(body).length));
  });
  await page.goto(target.route);
  await page.waitForLoadState("networkidle");
  // A page with an answer on its first visit is counted once the answer stands, with all its files.
  if (target.link === undefined && target.play !== true) {
    await expect(page.getByText(target.answer(meta), { exact: false }).first()).toBeVisible({ timeout: 5000 });
    await page.waitForLoadState("networkidle");
  }
  if (target.play === true) {
    await page.getByRole("button", playOf(target)).first().click();
    await expect(page.getByRole("button", { name: "New games", exact: true })).toBeVisible({
      timeout: 5000,
    });
    await page.waitForLoadState("networkidle");
  }
  const all = await Promise.all(sizes);
  await context.close();
  return { total: all.reduce((sum, size) => sum + size, 0), files: all.length };
}

test("the first visit of every page moves under 1.5 MB gzipped, and the table is printed", async ({
  browser,
}) => {
  const meta = JSON.parse(realFile("meta.json")) as Meta;
  const rows: string[] = [];
  for (const target of PAGES) {
    const { total, files } = await firstVisitBytes(browser, target, meta);
    rows.push(`${target.name.padEnd(22)} ${String(total).padStart(9)} bytes gzip  ${files} files`);
    expect(total, `${target.name} first visit`).toBeLessThan(1.5 * 1024 * 1024);
  }
  console.log(`First visit, gzipped, per page:\n${rows.join("\n")}`);
});
