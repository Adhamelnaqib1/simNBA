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

/** How long a page is given to finish a change before the spoken texts are read: longer than its rest. */
const SETTLE_MS = 1_500;

/**
 * Starts recording what the page's status lines say: each change to a non-empty text, in order.
 * A status that is announced twice shows twice, which a count of the status elements cannot show.
 */
export async function recordSpoken(page: Page): Promise<void> {
  await page.evaluate(() => {
    const recorder = window as Window & { __spoken?: string[] };
    recorder.__spoken = [];
    const seen = new WeakMap<Element, string>();
    const read = () => {
      for (const status of document.querySelectorAll('[role="status"]')) {
        const text = (status.textContent ?? "").trim();
        if (seen.get(status) === text) continue;
        seen.set(status, text);
        if (text !== "") recorder.__spoken?.push(text);
      }
    };
    new MutationObserver(read).observe(document, { subtree: true, childList: true, characterData: true });
    read();
  });
}

/** The texts recorded by recordSpoken, after the page has had time to finish its changes. */
export async function spokenTexts(page: Page): Promise<string[]> {
  await page.evaluate((ms) => new Promise((resolve) => setTimeout(resolve, ms)), SETTLE_MS);
  return page.evaluate(() => (window as Window & { __spoken?: string[] }).__spoken ?? []);
}

/** How many times the page has said this text, read after it has settled. */
export async function announcedCount(page: Page, text: string): Promise<number> {
  return (await spokenTexts(page)).filter((said) => said === text).length;
}
