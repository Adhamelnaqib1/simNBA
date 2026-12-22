import { expect, test } from "@playwright/test";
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

  test("the site icon loads and no icon request returns 404", async ({ page }) => {
    // Prefetch 404s for pages that do not exist yet are expected, so only icon URLs are checked.
    const missingIcons: string[] = [];
    page.on("response", (response) => {
      if (response.status() === 404 && response.url().includes("icon")) {
        missingIcons.push(response.url());
      }
    });
    await page.goto("/");
    await page.waitForLoadState("networkidle");
    expect(missingIcons).toEqual([]);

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

test.describe("layout width", () => {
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
