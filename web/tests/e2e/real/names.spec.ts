import { expect, test } from "@playwright/test";

import type { PlayersFile } from "../../../lib/data/types";

import { REAL_DATA_SKIP, nameStart, realFile } from "./realData";

test.skip(REAL_DATA_SKIP !== null, REAL_DATA_SKIP ?? "");

// No browser here: a plain loop over every name in the real export. The pattern a name becomes must
// match that name followed by the separators the pages use, and must not match a longer word.
test("the name pattern matches every player's name in the export, with the separators the pages use", () => {
  const players = (JSON.parse(realFile("players.json")) as PlayersFile).players;
  const failures: string[] = [];
  for (const player of players) {
    const pattern = nameStart(player.name);
    const separators = [`${player.name}, position G`, `${player.name} MIA`, player.name];
    for (const text of separators) {
      if (!pattern.test(text)) failures.push(`${JSON.stringify(text)} does not match ${pattern}`);
    }
    if (pattern.test(`${player.name}x`)) failures.push(`${JSON.stringify(player.name)} matches a longer word`);
  }
  expect(failures).toEqual([]);
  expect(players.length).toBeGreaterThan(2000);
});
