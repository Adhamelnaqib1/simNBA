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
