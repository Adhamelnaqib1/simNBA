import { expect, test } from "@playwright/test";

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
});

test.describe("body background follows --paper", () => {
  for (const scheme of ["light", "dark"] as const) {
    test(`in ${scheme} mode`, async ({ page }) => {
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
      expect(paper).not.toBe("");
      expect(body).toBe(paper);
    });
  }
});

test.describe("phone layout", () => {
  test.skip(PHONE_ONLY, "runs at 390px only");

  test("the page does not scroll sideways at 390px", async ({ page }) => {
    await page.goto("/");
    const widths = await page.evaluate(() => ({
      scroll: document.documentElement.scrollWidth,
      client: document.documentElement.clientWidth,
    }));
    expect(widths.scroll).toBe(widths.client);
  });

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
