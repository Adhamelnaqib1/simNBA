import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

// The real export, when SIMNBA_SITE_DATA names its folder. The season picker offers every year in
// seasons/index.json, so each listed year must have its file, and no file may be left out.
const SITE_DATA = process.env.SIMNBA_SITE_DATA;

/** Seasons index.json lists with no file, and files it leaves out. Empty when they agree. */
function seasonIndexProblems(listed: readonly string[], files: readonly string[]): string[] {
  const haveFile = new Set(files);
  const isListed = new Set(listed);
  return [
    ...listed.filter((season) => !haveFile.has(season)).map((season) => `${season} is listed with no file`),
    ...files
      .filter((season) => !isListed.has(season))
      .map((season) => `${season} has a file but is not listed`),
  ];
}

describe("the season check", () => {
  it("passes when the listed years are the files, and names each mismatch", () => {
    expect(seasonIndexProblems(["2026-27", "2007-08"], ["2026-27", "2007-08"])).toEqual([]);
    expect(seasonIndexProblems(["2026-27", "1999-00"], ["2026-27"])).toEqual([
      "1999-00 is listed with no file",
    ]);
    expect(seasonIndexProblems(["2026-27"], ["2026-27", "1999-00"])).toEqual([
      "1999-00 has a file but is not listed",
    ]);
  });
});

describe("seasons/index.json of the real export", () => {
  it.skipIf(SITE_DATA === undefined)(
    "lists exactly the season files, newest first, with no repeats",
    () => {
      const dir = `${SITE_DATA ?? ""}/seasons`;
      const index = JSON.parse(readFileSync(`${dir}/index.json`, "utf8")) as { seasons: string[] };
      const files = readdirSync(dir)
        .filter((name) => name !== "index.json" && name.endsWith(".json"))
        .map((name) => name.slice(0, -".json".length));
      expect(seasonIndexProblems(index.seasons, files)).toEqual([]);
      expect(index.seasons).toEqual([...files].sort().reverse());
      expect(new Set(index.seasons).size).toBe(index.seasons.length);
    },
  );
});

describe("the season model's held-out seasons of the real export", () => {
  it.skipIf(SITE_DATA === undefined)(
    "names the two held-out seasons the sentence about the refit is written for",
    () => {
      const index = JSON.parse(readFileSync(`${SITE_DATA ?? ""}/seasons/index.json`, "utf8")) as {
        test: { heldout: string };
      };
      expect(
        index.test.heldout,
        "The held-out seasons changed. Rewrite TWICE_SCORED_SENTENCE in components/ui/words.ts to match them.",
      ).toBe("Test seasons 2024-25 and 2025-26");
    },
  );
});
