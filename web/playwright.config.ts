import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

// e2e runs against the built static site (web/out), the same files a host serves.
// Each checkout gets its own port, derived from its absolute path, so two checkouts testing at
// once never test each other's build. The same path gives the same port in every process that
// loads this file. SIMNBA_E2E_PORT overrides it when two checkouts happen to share a port.
const PORT_FIRST = 24000;
const PORT_COUNT = 1000;
const WEB_DIR = fileURLToPath(new URL(".", import.meta.url));

function checkoutPort(webDir: string): number {
  const digest = createHash("sha256").update(webDir).digest();
  return PORT_FIRST + (digest.readUInt32BE(0) % PORT_COUNT);
}

function resolvePort(override: string | undefined): number {
  if (override === undefined || override === "") return checkoutPort(WEB_DIR);
  const port = Number(override);
  if (!Number.isInteger(port) || port < 1024 || port > 65535) {
    throw new Error(`SIMNBA_E2E_PORT must be a whole number from 1024 to 65535, got "${override}"`);
  }
  return port;
}

const PORT = resolvePort(process.env.SIMNBA_E2E_PORT);
const BASE_URL = `http://127.0.0.1:${PORT}`;

// Installed Chrome stalls on launch more often than the headless shell: in 200 repeats of one
// test on this machine, installed Chrome stalled 4 times and the headless shell never did. Set
// SIMNBA_E2E_BROWSER to the shell's binary to use it. Unset, the projects use installed Chrome.
const BROWSER_PATH = process.env.SIMNBA_E2E_BROWSER;
if (BROWSER_PATH !== undefined && BROWSER_PATH !== "" && !existsSync(BROWSER_PATH)) {
  throw new Error(`SIMNBA_E2E_BROWSER points to no file: ${BROWSER_PATH}`);
}

function browserFor(viewport: { width: number; height: number }) {
  const base = { ...devices["Desktop Chrome"], viewport };
  if (BROWSER_PATH === undefined || BROWSER_PATH === "") return { ...base, channel: "chrome" };
  return { ...base, launchOptions: { executablePath: BROWSER_PATH } };
}

export default defineConfig({
  testDir: "./tests/e2e",
  fullyParallel: true,
  // Four workers made Chrome stall on launch ("Test timeout ... setting up context") in
  // 4 of 11 runs. Two workers still stall: 10 of 400 runs of one test (T21, machine shared with
  // other sessions), each in browser.newContext before any request, so the e2e server is not the
  // cause. Do not add retries to hide a stall.
  workers: 2,
  forbidOnly: Boolean(process.env.CI),
  reporter: [["list"]],
  use: {
    baseURL: BASE_URL,
    trace: "retain-on-failure",
  },
  webServer: {
    // The server is started here every time. Reusing a server already on the port could test
    // another checkout's build, so a port that is taken is an error, not something to reuse.
    command: `node tests/e2e/server.mjs out ${PORT}`,
    cwd: WEB_DIR,
    url: BASE_URL,
    reuseExistingServer: false,
    stdout: "ignore",
    stderr: "pipe",
  },
  projects: [
    // The fixture pages and the real-export specs are separate: the real specs run on the normal
    // build (npm run build) with web/public/data, and each skips itself when that data is absent.
    {
      name: "desktop",
      use: browserFor({ width: 1360, height: 850 }),
      testIgnore: "real/**",
    },
    {
      name: "phone",
      use: browserFor({ width: 390, height: 844 }),
      testIgnore: "real/**",
    },
    {
      name: "real",
      testMatch: "real/**/*.spec.ts",
      use: browserFor({ width: 1360, height: 850 }),
    },
    {
      name: "real-phone",
      testMatch: "real/**/*.spec.ts",
      use: browserFor({ width: 390, height: 844 }),
    },
  ],
});
