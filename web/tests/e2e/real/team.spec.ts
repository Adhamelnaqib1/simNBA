import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

import { floorIds } from "../../../components/pages/team/rosterState";
import { loadTeamFiles, openingState } from "../../../components/pages/team/teamFiles";
import { expectNoSidewaysScroll } from "../helpers";
import { REAL_DATA_SKIP, expectCleanText, realEngine, realLoaders, signed, watchPage } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

/** The team builder's opening number, worked out from the real files through the engine. */
async function expectedOpeningNet(): Promise<string> {
  const loaders = realLoaders();
  const files = await loadTeamFiles({ data: loaders, engine: realEngine() });
  const start = openingState(files, { team: null, slots: [], floor: [] });
  if (start === undefined) throw new Error("the real export has no team to open");
  const answer = await realEngine().team(
    { team: start.team, slots: [...start.slots], floor: floorIds(start) },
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
