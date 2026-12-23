import { existsSync, readFileSync } from "node:fs";
import { extname } from "node:path";
import { fileURLToPath } from "node:url";

import type { Page, Route } from "@playwright/test";

/** The fixture data set, served in place of the exported files `/data/` would hold. */
const FIXTURE_DIR = fileURLToPath(new URL("../fixtures/data/", import.meta.url));
const DATA_PATH = "/data/";

const CONTENT_TYPES: Record<string, string> = {
  ".json": "application/json",
  ".bin": "application/octet-stream",
};

/** Answers every `/data/**` request from the fixture data set. */
export async function useFixtureData(page: Page): Promise<void> {
  await page.route("**/data/**", async (route) => {
    await serveFixture(route);
  });
}

/**
 * Fails the first `times` requests for `file` (for example `league.json`) with a dropped
 * connection, then lets the fixture through. Register it after `useFixtureData`.
 */
export async function failData(page: Page, file: string, times: number): Promise<void> {
  let remaining = times;
  await page.route(`**/data/${file}`, async (route) => {
    if (remaining > 0) {
      remaining -= 1;
      await route.abort("failed");
      return;
    }
    await route.fallback();
  });
}

async function serveFixture(route: Route): Promise<void> {
  const { pathname } = new URL(route.request().url());
  const file = pathname.startsWith(DATA_PATH) ? pathname.slice(DATA_PATH.length) : "";
  const path = FIXTURE_DIR + file;
  if (file === "" || file.split("/").includes("..") || !existsSync(path)) {
    await route.fulfill({ status: 404, body: "" });
    return;
  }
  await route.fulfill({
    status: 200,
    contentType: CONTENT_TYPES[extname(file)] ?? "application/octet-stream",
    body: readFileSync(path),
  });
}
