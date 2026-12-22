import { expect, type Page } from "@playwright/test";

/**
 * Fails when the page is wider than the window, so the user would have to scroll sideways.
 * html and body clip their overflow, so the check reads body's scrollWidth, which still
 * reports content that spills past the window.
 */
export async function expectNoSidewaysScroll(page: Page): Promise<void> {
  const { bodyWidth, windowWidth } = await page.evaluate(() => ({
    bodyWidth: document.body.scrollWidth,
    windowWidth: window.innerWidth,
  }));
  expect(bodyWidth).toBeLessThanOrEqual(windowWidth);
}
