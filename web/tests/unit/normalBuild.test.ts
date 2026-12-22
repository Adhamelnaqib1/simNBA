/**
 * Checks the output of a normal build: no test page and no sample numbers in web/out.
 *
 * It reads web/out, so it must run only against a fresh normal build. It is gated by
 * SIMNBA_NORMAL_BUILD=1 so that a plain `npm test` (which has no build) does not fail on it, and
 * with the gate on a missing build fails rather than passing. Run it as:
 *
 *   npm --prefix web run build && SIMNBA_NORMAL_BUILD=1 npm --prefix web test -- normalBuild
 *
 * A build:e2e output fails it, by design: it holds the test pages.
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

/** Unique text of the sample engine. It is a string literal, so minifying keeps it. */
const SAMPLE_MARKER = "simnba-sample-8c41e2";
const OUT = fileURLToPath(new URL("../../out/", import.meta.url));

/** Every file under a folder, found recursively. */
function filesUnder(folder: string): string[] {
  return readdirSync(folder, { withFileTypes: true }).flatMap((entry) => {
    const path = join(folder, entry.name);
    return entry.isDirectory() ? filesUnder(path) : [path];
  });
}

describe.runIf(process.env.SIMNBA_NORMAL_BUILD === "1")("a normal build", () => {
  it("is there to check", () => {
    expect(existsSync(join(OUT, "index.html")), "run npm --prefix web run build first").toBe(true);
  });

  it("has no test page folder", () => {
    expect(existsSync(join(OUT, "parts"))).toBe(false);
  });

  it("holds no sample engine text in any file", () => {
    for (const file of filesUnder(OUT)) {
      expect(readFileSync(file).includes(SAMPLE_MARKER), file).toBe(false);
    }
  });
});
