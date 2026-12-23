import { expect, test } from "@playwright/test";

/** The test pages the list links to. Some come from later tasks; the list links to all of them. */
const TEST_PAGES = [
  "/parts/board/",
  "/parts/ui/",
  "/parts/team/",
  "/parts/swap/",
  "/parts/simulator/",
  "/parts/trade/",
  "/parts/eras/",
  "/parts/fit/",
  "/parts/tested/",
  "/parts/answers/",
];

test("the test pages list opens, is marked as not for search, and links to every test page", async ({
  page,
}) => {
  await page.goto("/parts/");
  await expect(
    page.getByRole("heading", { level: 1, name: "Test pages with sample numbers" }),
  ).toBeVisible();
  await expect(page.locator('meta[name="robots"]')).toHaveAttribute("content", /noindex/);
  for (const href of TEST_PAGES) {
    await expect(page.locator(`main a[href="${href}"]`)).toHaveCount(1);
  }
});

/**
 * The last good answer survives a problem and a failure: a key that came back after either still
 * shows the answer it had, marked as old, and a key that never answered shows none.
 */
test("the answer hook keeps the last good answer through a problem and a failure", async ({
  page,
}) => {
  await page.goto("/parts/answers/");
  const answer = page.getByTestId("answer");
  const previous = page.getByTestId("previous");
  const button = (name: string) => page.getByRole("button", { name, exact: true });

  await button("Answer").click();
  await expect(answer).toHaveAttribute("data-status", "ready");

  await button("Show key B").click();
  await button("Problem").click();
  await expect(answer).toHaveAttribute("data-status", "problem");

  await button("Show key A").click();
  await expect(answer).toHaveAttribute("data-status", "working");
  await expect(previous).toHaveText("Previous for key A: 1");

  await button("Show key B").click();
  await button("Fail").click();
  await expect(answer).toHaveAttribute("data-status", "failed");

  await button("Show key A").click();
  await expect(answer).toHaveAttribute("data-status", "working");
  await expect(previous).toHaveText("Previous for key A: 1");
});

/**
 * Drives useAnswer through its wiring on /parts/answers/. The page's engine answers only when a
 * button does, so each step is exact. Each step checks one part of the hook's wiring: cleanup
 * (the dropped question is aborted), key, latest ask, attempt (retry), enabled, previous.
 */
test("the answer hook asks, drops, answers, retries and keeps the last answer", async ({ page }) => {
  await page.goto("/parts/answers/");
  const answer = page.getByTestId("answer");
  const log = page.getByTestId("log").locator("li");
  const previous = page.getByTestId("previous");
  const button = (name: string) => page.getByRole("button", { name, exact: true });

  // The first question is asked when the page opens.
  await expect(answer).toHaveAttribute("data-status", "working");
  await expect(log).toHaveText(["asked A v1"]);
  await expect(previous).toHaveText("Previous: none");

  // Changing the key drops the running question (it is aborted) and asks the new key.
  await button("Show key B").click();
  await expect(log).toHaveText(["asked A v1", "aborted A v1", "asked B v1"]);
  await expect(answer).toHaveAttribute("data-status", "working");

  await button("Answer").click();
  await expect(answer).toHaveAttribute("data-status", "ready");
  await expect(page.getByTestId("value")).toHaveText("1");

  // A new ask under the same key is not asked again.
  await button("New version").click();
  await expect(log).toHaveText(["asked A v1", "aborted A v1", "asked B v1", "answered B v1"]);
  await expect(answer).toHaveAttribute("data-status", "ready");

  // Back to key A: working, showing key B's answer as old; the question uses the latest ask.
  await button("Show key A").click();
  await expect(log).toHaveText([
    "asked A v1",
    "aborted A v1",
    "asked B v1",
    "answered B v1",
    "asked A v2",
  ]);
  await expect(answer).toHaveAttribute("data-status", "working");
  await expect(previous).toHaveText("Previous for key B: 1");

  await button("Answer").click();
  await expect(answer).toHaveAttribute("data-status", "ready");
  await expect(page.getByTestId("value")).toHaveText("2");

  // Going idle drops the previous answer, so turning asking back on starts with none.
  await button("Turn asking off").click();
  await expect(answer).toHaveAttribute("data-status", "idle");
  await button("Turn asking on").click();
  await expect(log).toHaveText([
    "asked A v1",
    "aborted A v1",
    "asked B v1",
    "answered B v1",
    "asked A v2",
    "answered A v2",
    "asked A v2",
  ]);
  await expect(answer).toHaveAttribute("data-status", "working");
  await expect(previous).toHaveText("Previous: none");

  // A failure keeps its cause and offers a retry, which asks again.
  await button("Fail").click();
  await expect(answer).toHaveAttribute("data-status", "failed");
  await expect(page.getByTestId("cause")).toHaveText("the engine broke");
  await button("Retry").click();
  await expect(log).toHaveCount(8);
  await expect(log.nth(7)).toHaveText("asked A v2");
  await button("Answer").click();
  await expect(answer).toHaveAttribute("data-status", "ready");
  await expect(page.getByTestId("value")).toHaveText("2");
});
