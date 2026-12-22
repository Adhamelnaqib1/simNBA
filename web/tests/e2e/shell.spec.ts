import { spawn, type ChildProcess } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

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

// The tests below set their own viewport, so every project gives the same result. Run them
// once, in the first project in the config. The check reads the config, not a project name,
// so renaming a project cannot switch these tests off.
const skipUnlessFirstProject = (testInfo: TestInfo): void => {
  const first = testInfo.config.projects[0];
  test.skip(
    testInfo.project.name !== first?.name,
    "sets its own viewport; runs once, in the first project",
  );
};

const HINT_SELECTOR = (edge: "start" | "end") => `[data-nav-hint="${edge}"]`;

/** Asserts which scroll hints are drawn: each edge that has links hidden past it. */
async function expectHints(page: Page, edges: readonly ("start" | "end")[]): Promise<void> {
  for (const edge of ["start", "end"] as const) {
    await expect(page.locator(HINT_SELECTOR(edge))).toHaveCount(edges.includes(edge) ? 1 : 0);
  }
}

/**
 * Opens the home page and waits until its scripts run, then moves to the width the test needs.
 * A nav hint only appears after hydration, so seeing one at 390px proves the page runs. Without
 * that wait, "no hint" passes on a page whose scripts never loaded.
 */
async function openRunningPage(page: Page, width: number): Promise<void> {
  await page.setViewportSize({ width: 390, height: 850 });
  await page.goto("/");
  await expectHints(page, ["end"]);
  await page.setViewportSize({ width, height: 850 });
}

type Box = { x: number; y: number; width: number; height: number };

/** Tests whether two boxes share any area. */
function overlaps(a: Box, b: Box): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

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
  test.beforeEach(({}, testInfo) => skipUnlessFirstProject(testInfo));

  for (const width of [390, 768]) {
    test(`every focused nav link is fully in view at ${width}px`, async ({ page }) => {
      await openRunningPage(page, width);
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

  test("a mouse press on a cut-off link does not scroll the nav at 390px", async ({ page }) => {
    await openRunningPage(page, 390);
    const nav = page.getByRole("navigation", { name: "Tools" });
    const navBox = await nav.boundingBox();
    expect(navBox).not.toBeNull();
    // The link that straddles the nav's right edge is the one a mouse press must not move.
    let cut: { x: number; y: number; height: number } | null = null;
    for (const link of await nav.getByRole("link").all()) {
      const box = await link.boundingBox();
      const right = (navBox?.x ?? 0) + (navBox?.width ?? 0);
      if (box && box.x < right && box.x + box.width > right) {
        cut = { x: box.x, y: box.y, height: box.height };
      }
    }
    expect(cut).not.toBeNull();
    const before = await nav.evaluate((element) => element.scrollLeft);
    // Press on the visible part of the link, then release away from it so no click navigates.
    await page.mouse.move((cut?.x ?? 0) + 4, (cut?.y ?? 0) + (cut?.height ?? 0) / 2);
    await page.mouse.down();
    await page.mouse.move(0, 0);
    await page.mouse.up();
    expect(await nav.evaluate((element) => element.scrollLeft)).toBe(before);
  });
});

test.describe("nav scroll hint", () => {
  test.beforeEach(({}, testInfo) => skipUnlessFirstProject(testInfo));

  const CASES = [
    { width: 390, atStart: ["end"], atEnd: ["start"] },
    { width: 768, atStart: ["end"], atEnd: ["start"] },
    // Everything fits at 1360px, so no hint at either end.
    { width: 1360, atStart: [], atEnd: [] },
  ] as const;

  for (const { width, atStart, atEnd } of CASES) {
    test(`a hint marks only the hidden end, at both ends of the nav at ${width}px`, async ({
      page,
    }) => {
      await openRunningPage(page, width);
      const nav = page.getByRole("navigation", { name: "Tools" });
      await expectHints(page, atStart);

      await nav.evaluate((element) => {
        element.scrollLeft = element.scrollWidth;
      });
      await expectHints(page, atEnd);
      if (width === 1360) {
        expect(await nav.evaluate((element) => element.scrollLeft)).toBe(0);
      }
    });
  }

  // The links grow wider while the nav and the page stay the same size, as when a font
  // or a letter-spacing rule arrives late. The hint must follow the content, not the box.
  test("a hint appears when the links grow wider and the nav does not", async ({ page }) => {
    await openRunningPage(page, 1024);
    await expectHints(page, []);

    await page.addStyleTag({ content: "nav a { letter-spacing: 4px; }" });
    await expectHints(page, ["end"]);
  });

  test("the hint goes when the links shrink back and the nav does not change", async ({
    page,
  }) => {
    await openRunningPage(page, 1024);
    const style = await page.addStyleTag({ content: "nav a { letter-spacing: 4px; }" });
    await expectHints(page, ["end"]);

    await style.evaluate((element) => (element as Element).remove());
    await expectHints(page, []);
  });

  // The content is wider than the nav at both sizes, so only the nav's own size changes.
  test("the hint follows a nav that narrows while its links stay wide", async ({ page }) => {
    await openRunningPage(page, 1024);
    await page.addStyleTag({ content: "nav a { letter-spacing: 4px; }" });
    await expectHints(page, ["end"]);
    const nav = page.getByRole("navigation", { name: "Tools" });
    await nav.evaluate((element) => {
      element.scrollLeft = element.scrollWidth;
    });
    await expectHints(page, ["start"]);

    await page.setViewportSize({ width: 900, height: 850 });
    await expectHints(page, ["start", "end"]);
  });

  test("the hints follow a resize, on the way up and down", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 850 });
    await page.goto("/");
    await expectHints(page, ["end"]);

    await page.setViewportSize({ width: 1360, height: 850 });
    await expectHints(page, []);

    await page.setViewportSize({ width: 390, height: 850 });
    await expectHints(page, ["end"]);
  });

  test("the hints are not focusable, not read aloud and take no clicks", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 850 });
    await page.goto("/");
    const hint = page.locator(HINT_SELECTOR("end"));
    await expect(hint).toHaveCount(1);
    await expect(hint).toHaveAttribute("aria-hidden", "true");
    await expect(hint).toHaveCSS("pointer-events", "none");
    // A non-focusable element reports tabIndex -1 and cannot take keyboard focus.
    expect(await hint.evaluate((element) => (element as HTMLElement).tabIndex)).toBe(-1);
  });

  test("no hint covers a focused link while the user tabs through the nav at 390px", async ({
    page,
  }) => {
    await openRunningPage(page, 390);
    const nav = page.getByRole("navigation", { name: "Tools" });
    await page.keyboard.press("Tab");
    await page.keyboard.press("Tab");
    for (let index = 0; index < NAV_LINKS.length; index += 1) {
      await page.keyboard.press("Tab");
      const focused = await expectFocusedNavLinkInView(page, nav);
      expect(focused).toBe(NAV_LINKS[index]?.name);
      const linkBox = await page.locator("nav a:focus").boundingBox();
      for (const edge of ["start", "end"] as const) {
        const hint = page.locator(HINT_SELECTOR(edge));
        // An absent hint has no box to check against; boundingBox would wait for it.
        if ((await hint.count()) === 0) continue;
        const hintBox = await hint.boundingBox();
        if (!linkBox || !hintBox) {
          throw new Error(`no box for the focused link or the ${edge} hint`);
        }
        expect(overlaps(linkBox, hintBox)).toBe(false);
      }
    }
  });
});

test.describe("layout width", () => {
  test.beforeEach(({}, testInfo) => skipUnlessFirstProject(testInfo));

  for (const width of [320, 390, 768, 1360]) {
    test(`no sideways scroll at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 850 });
      await page.goto("/");
      await expectNoSidewaysScroll(page);
    });
  }

  test("the last nav link is inside the viewport at 768px", async ({ page }) => {
    await openRunningPage(page, 768);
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

const SERVER_SCRIPT = fileURLToPath(new URL("./server.mjs", import.meta.url));

/** Asks the OS for a port nobody is listening on. */
async function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const probe = createServer();
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const address = probe.address();
      probe.close(() => resolve(typeof address === "object" && address ? address.port : 0));
    });
  });
}

/** Starts the test server on a folder and resolves once it reports that it listens. */
async function startServer(folder: string, port: number): Promise<ChildProcess> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [SERVER_SCRIPT, folder, String(port)], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    child.stdout.on("data", (chunk: Buffer) => {
      output += chunk.toString();
      if (output.includes("listening")) resolve(child);
    });
    child.stderr.on("data", (chunk: Buffer) => {
      output += chunk.toString();
    });
    child.once("exit", (code) => reject(new Error(`server exited with ${code}: ${output}`)));
  });
}

/** Runs the test server to the end and returns its exit code and error output. */
async function runServer(args: string[]): Promise<{ code: number | null; stderr: string }> {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [SERVER_SCRIPT, ...args], {
      stdio: ["ignore", "ignore", "pipe"],
    });
    let stderr = "";
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString();
    });
    // "close", not "exit": exit can come before the error text has been read from the pipe.
    child.once("close", (code) => resolve({ code, stderr }));
  });
}

test.describe("test server", () => {
  const SECRET = "outside-the-folder-secret";
  let root: string;
  let site: string;
  let child: ChildProcess | undefined;
  let base: string;

  test.beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "simnba-server-"));
    site = join(root, "site");
    mkdirSync(join(site, "sub"), { recursive: true });
    mkdirSync(join(root, "outside"));
    writeFileSync(join(root, "outside", "secret.txt"), SECRET);
    writeFileSync(join(site, "index.html"), "home");
    writeFileSync(join(site, "sub", "index.html"), "sub home");
    writeFileSync(join(site, "404.html"), "custom missing");
    writeFileSync(join(site, "page.html"), "page");
    for (const name of ["app.js", "site.css", "data.json", "icon.svg", "font.woff2"]) {
      writeFileSync(join(site, name), name);
    }
    for (const name of ["notes.txt", "picture.png", "favicon.ico", "blob.bin"]) {
      writeFileSync(join(site, name), name);
    }
    const port = await freePort();
    base = `http://127.0.0.1:${port}`;
    child = await startServer(site, port);
  });

  test.afterAll(() => {
    child?.kill();
    rmSync(root, { recursive: true, force: true });
  });

  const CONTENT_TYPES: readonly (readonly [string, string])[] = [
    ["page.html", "text/html"],
    ["app.js", "text/javascript"],
    ["site.css", "text/css"],
    ["data.json", "application/json"],
    ["icon.svg", "image/svg+xml"],
    ["font.woff2", "font/woff2"],
    ["notes.txt", "text/plain"],
    ["picture.png", "image/png"],
    ["favicon.ico", "image/x-icon"],
    ["blob.bin", "application/octet-stream"],
  ];

  for (const [name, type] of CONTENT_TYPES) {
    test(`${name} is sent as ${type}`, async ({ request }) => {
      const response = await request.get(`${base}/${name}`);
      expect(response.status()).toBe(200);
      const contentType = response.headers()["content-type"] ?? "";
      expect(contentType.split(";")[0]).toBe(type);
    });
  }

  test("a folder URL serves that folder's index.html", async ({ request }) => {
    expect(await (await request.get(`${base}/`)).text()).toBe("home");
    expect(await (await request.get(`${base}/sub/`)).text()).toBe("sub home");
  });

  test("a missing file gets the 404 page with status 404", async ({ request }) => {
    const response = await request.get(`${base}/no-such-file.html`);
    expect(response.status()).toBe(404);
    expect(await response.text()).toBe("custom missing");
  });

  test("a path that leaves the folder is refused and its file is not sent", async ({
    request,
  }) => {
    for (const path of ["/%2e%2e%2foutside%2fsecret.txt", "/..%2foutside%2fsecret.txt"]) {
      const response = await request.get(`${base}${path}`);
      expect([400, 404]).toContain(response.status());
      expect(await response.text()).not.toContain(SECRET);
    }
  });

  test("a NUL byte or a malformed escape gets 400 or 404, and the server keeps serving", async ({
    request,
  }) => {
    for (const path of ["/page.html%00", "/%E0%A4%A", "/%zz"]) {
      const response = await request.get(`${base}${path}`);
      expect([400, 404]).toContain(response.status());
    }
    expect((await request.get(`${base}/page.html`)).status()).toBe(200);
  });

  test("only GET and HEAD are served", async ({ request }) => {
    expect((await request.post(`${base}/page.html`, { data: "x" })).status()).toBe(405);
    const head = await request.head(`${base}/page.html`);
    expect(head.status()).toBe(200);
  });

  test("300 parallel requests are all answered", async ({ request }) => {
    const statuses = await Promise.all(
      Array.from({ length: 300 }, async () => (await request.get(`${base}/page.html`)).status()),
    );
    expect(statuses.filter((status) => status !== 200)).toEqual([]);
  });

  test("a port that is taken is refused with a clear message", async () => {
    const taken = createServer();
    await new Promise<void>((resolve) => taken.listen(0, "127.0.0.1", resolve));
    const address = taken.address();
    const port = typeof address === "object" && address ? address.port : 0;
    try {
      const { code, stderr } = await runServer([site, String(port)]);
      expect(code).not.toBe(0);
      expect(stderr).toMatch(new RegExp(`port ${port} is already in use`));
    } finally {
      await new Promise<void>((resolve) => taken.close(() => resolve()));
    }
  });

  test("a missing folder is refused with a clear message", async () => {
    const { code, stderr } = await runServer([join(root, "missing"), String(await freePort())]);
    expect(code).not.toBe(0);
    expect(stderr).toMatch(/folder .* does not exist/);
  });
});
