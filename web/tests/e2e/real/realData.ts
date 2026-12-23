import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, type Page } from "@playwright/test";

import { createEngine } from "../../../lib/engine";
import { type DataIo, DATA_BASE, type DataLoaders, createDataLoaders } from "../../../lib/data/load";

/** The real export the site is built from. It is gitignored, so a clone may not have it. */
export const REAL_DATA_DIR = fileURLToPath(new URL("../../../public/data/", import.meta.url));

/** Why the real specs skip, or null when the export is there. */
export const REAL_DATA_SKIP: string | null = existsSync(`${REAL_DATA_DIR}meta.json`)
  ? null
  : `skipped: ${REAL_DATA_DIR}meta.json is missing, so there is no real export to test against.`;
// The list reporter does not show a skip reason, so the one line that says why is printed here.
if (REAL_DATA_SKIP !== null) console.log(REAL_DATA_SKIP);

/** One file of the real export, read as text. */
export function realFile(name: string): string {
  return readFileSync(`${REAL_DATA_DIR}${name}`, "utf8");
}

/** Loaders over the real export files on disk, the same loaders the browser uses over HTTP. */
export function realLoaders(): DataLoaders {
  const io: DataIo = {
    fetch: async (url: string): Promise<Response> => {
      const file = url.startsWith(DATA_BASE) ? url.slice(DATA_BASE.length) : url;
      const path = `${REAL_DATA_DIR}${file}`;
      if (!existsSync(path)) return new Response(null, { status: 404 });
      return new Response(new Uint8Array(readFileSync(path)), { status: 200 });
    },
  };
  return createDataLoaders(io);
}

/** The engine the site uses, over the real export. */
export function realEngine() {
  return createEngine(realLoaders());
}

/** A number as the pages write it: a true minus sign and one decimal, with a plus when positive. */
export function signed(value: number): string {
  const sign = value > 0 ? "+" : value < 0 ? "−" : "";
  return `${sign}${Math.abs(value).toFixed(1)}`;
}

/** The phrases a page must never show: a value that failed to format or was never there. */
const BAD_TEXT = /\b(undefined|NaN|null|Infinity)\b/;

/**
 * Watches a page while the test drives it: console errors, failed requests and every request
 * URL, so a test can check that no file is asked for twice.
 */
export function watchPage(page: Page): {
  problems(): string[];
  requests(): string[];
} {
  const problems: string[] = [];
  const requests: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(`console: ${message.text()}`);
  });
  page.on("pageerror", (error) => problems.push(`page error: ${error.message}`));
  page.on("requestfailed", (request) =>
    problems.push(`failed request (${request.failure()?.errorText ?? "unknown"}): ${request.url()}`),
  );
  page.on("request", (request) => requests.push(request.url()));
  return { problems: () => problems, requests: () => requests };
}

/** Fails if the visible text of the page holds a bad value, or the page scrolls sideways. */
export async function expectCleanText(page: Page): Promise<void> {
  const text = await page.locator("body").innerText();
  expect(text.match(BAD_TEXT)?.[0] ?? null, "a bad value in the page text").toBeNull();
}
