import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";
import { expectNoSidewaysScroll } from "./helpers";

const NAV_LINKS = [
  { name: "Team builder", href: "/" },
  { name: "Player swap", href: "/swap/" },
  { name: "System fit", href: "/fit/" },
  { name: "Era machine", href: "/eras/" },
  { name: "Simulator", href: "/simulator/" },
  { name: "Trade lab", href: "/trade/" },
  { name: "How it was tested", href: "/tested/" },
];

const PHONE_ONLY = ({ viewport }: { viewport: { width: number } | null }) =>
  (viewport?.width ?? 0) > 720;

// The tests below set their own viewport, so the desktop project alone covers them.
const skipUnlessDesktop = (testInfo: TestInfo): void => {
  test.skip(testInfo.project.name !== "desktop", "sets its own viewport; desktop project only");
};

/**
 * Tabs through the nav and asserts the focused link lies inside the nav's visible box.
 * Returns the link's text so the caller can check the order.
 */
async function expectFocusedNavLinkInView(page: Page, nav: Locator): Promise<string> {
  const focused = page.locator("nav a:focus");
  await expect(focused).toHaveCount(1);
  const linkBox = await focused.boundingBox();
  const navBox = await nav.boundingBox();
  expect(linkBox).not.toBeNull();
  expect(navBox).not.toBeNull();
  // Half a pixel of slack absorbs sub-pixel rounding in the layout.
  expect(linkBox?.x ?? 0).toBeGreaterThanOrEqual((navBox?.x ?? 0) - 0.5);
  expect((linkBox?.x ?? 0) + (linkBox?.width ?? 0)).toBeLessThanOrEqual(
    (navBox?.x ?? 0) + (navBox?.width ?? 0) + 0.5,
  );
  return (await focused.textContent()) ?? "";
}

test.describe("app shell", () => {
  test("nav has the seven links in order", async ({ page }) => {
    await page.goto("/");
    const links = page.getByRole("navigation", { name: "Tools" }).getByRole("link");
    await expect(links).toHaveCount(NAV_LINKS.length);
    for (const [index, link] of NAV_LINKS.entries()) {
      const item = links.nth(index);
      await expect(item).toHaveText(link.name);
      await expect(item).toHaveAttribute("href", link.href);
    }
  });

  test("the current page is marked", async ({ page }) => {
    await page.goto("/");
    const current = page.locator('nav [aria-current="page"]');
    await expect(current).toHaveCount(1);
    await expect(current).toHaveText("Team builder");
  });

  test("the skip link moves focus to main", async ({ page }) => {
    await page.goto("/");
    await page.keyboard.press("Tab");
    const skip = page.getByRole("link", { name: "Skip to content" });
    await expect(skip).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("#main")).toBeFocused();
  });

  test("nothing requests a host other than 127.0.0.1", async ({ page }) => {
    const hosts = new Set<string>();
    page.on("request", (request) => hosts.add(new URL(request.url()).hostname));
    await page.goto("/");
    await page.waitForLoadState("networkidle");
    expect([...hosts]).toEqual(["127.0.0.1"]);
  });

  test("the home title reads Team builder, simNBA", async ({ page }) => {
    await page.goto("/");
    await expect(page).toHaveTitle("Team builder, simNBA");
  });

  test("the site icon loads", async ({ page }) => {
    await page.goto("/");
    const icon = page.locator('link[rel="icon"]');
    await expect(icon).toHaveCount(1);
    const href = await icon.getAttribute("href");
    const response = await page.request.get(new URL(href ?? "", page.url()).toString());
    expect(response.status()).toBe(200);
  });
});

test("body background follows --paper, light and dark", async ({ page }) => {
  const backgrounds: Record<string, string> = {};
  for (const scheme of ["light", "dark"] as const) {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto("/");
    const [body, paper] = await page.evaluate(() => {
      const probe = document.createElement("div");
      probe.style.backgroundColor = "var(--paper)";
      document.body.append(probe);
      const expected = getComputedStyle(probe).backgroundColor;
      probe.remove();
      return [getComputedStyle(document.body).backgroundColor, expected];
    });
    // A missing token makes both values transparent, so transparency must fail the test.
    expect(paper).not.toBe("rgba(0, 0, 0, 0)");
    expect(paper).not.toBe("");
    expect(body).toBe(paper);
    backgrounds[scheme] = body;
  }
  expect(backgrounds.light).not.toBe(backgrounds.dark);
});

test.describe("keyboard focus in the nav", () => {
  test.beforeEach(({}, testInfo) => skipUnlessDesktop(testInfo));

  for (const width of [390, 768]) {
    test(`every focused nav link is fully in view at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 850 });
      await page.goto("/");
      const nav = page.getByRole("navigation", { name: "Tools" });

      // Skip link and the wordmark come first; the seven nav links follow in order.
      await page.keyboard.press("Tab");
      await page.keyboard.press("Tab");
      const forward: string[] = [];
      for (let index = 0; index < NAV_LINKS.length; index += 1) {
        await page.keyboard.press("Tab");
        forward.push(await expectFocusedNavLinkInView(page, nav));
      }
      expect(forward).toEqual(NAV_LINKS.map((link) => link.name));

      const backward: string[] = [];
      for (let index = NAV_LINKS.length - 2; index >= 0; index -= 1) {
        await page.keyboard.press("Shift+Tab");
        backward.push(await expectFocusedNavLinkInView(page, nav));
      }
      expect(backward).toEqual(NAV_LINKS.slice(0, -1).map((link) => link.name).reverse());
    });
  }
});

test.describe("layout width", () => {
  test.beforeEach(({}, testInfo) => skipUnlessDesktop(testInfo));

  for (const width of [390, 768, 1360]) {
    test(`no sideways scroll at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 850 });
      await page.goto("/");
      await expectNoSidewaysScroll(page);
    });
  }

  test("the last nav link is inside the viewport at 768px", async ({ page }) => {
    await page.setViewportSize({ width: 768, height: 850 });
    await page.goto("/");
    const last = page.getByRole("navigation", { name: "Tools" }).getByRole("link").last();
    await last.focus();
    const box = await last.boundingBox();
    expect(box).not.toBeNull();
    expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(768);
  });

  test("How it was tested sits at the right end of the nav at 1360px", async ({ page }) => {
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto("/");
    const last = page.getByRole("navigation", { name: "Tools" }).getByRole("link", {
      name: "How it was tested",
    });
    const linkBox = await last.boundingBox();
    expect(linkBox).not.toBeNull();
    // The header's content edge: the wrap's right edge less its right padding.
    const contentRight = await page.locator("header .wrap").evaluate((wrap) => {
      const style = getComputedStyle(wrap);
      return wrap.getBoundingClientRect().right - parseFloat(style.paddingRight);
    });
    const linkRight = (linkBox?.x ?? 0) + (linkBox?.width ?? 0);
    expect(Math.abs(linkRight - contentRight)).toBeLessThanOrEqual(1);
  });
});

test.describe("phone layout", () => {
  test.skip(PHONE_ONLY, "runs at 390px only");

  test("every nav link and the wordmark are at least 44px high at 390px", async ({ page }) => {
    await page.goto("/");
    const targets = page.locator("header a");
    const count = await targets.count();
    expect(count).toBe(NAV_LINKS.length + 1);
    for (let index = 0; index < count; index += 1) {
      const box = await targets.nth(index).boundingBox();
      expect(box?.height ?? 0).toBeGreaterThanOrEqual(44);
    }
  });
});
