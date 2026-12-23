// Test pages only. The fixture's minutes have more decimals than the real export, which holds each
// player's minutes in whole tenths. A link carries whole tenths, so the sample teams are rounded the
// same way here, with the tenths that rounding leaves over going to the largest remainders, so each
// team still adds to 240.0. The real export does the same.

import type { TeamsFile } from "@/lib/data/types";
import type { PageSource } from "@/lib/results/source";
import { sampleSource, type SampleSourceOptions } from "@/tests/fixtures/sampleSource";

const TEAM_TENTHS = 2400;

/** One team's minutes as whole tenths of a minute, each team's total kept at 240.0. */
function roundTeam(minutes: readonly number[]): number[] {
  const exact = minutes.map((m) => m * 10);
  const floored = exact.map((t) => Math.floor(t));
  let missing = TEAM_TENTHS - floored.reduce((sum, t) => sum + t, 0);
  const byRemainder = exact.map((t, i) => i).sort((a, b) => (exact[b] ?? 0) % 1 - (exact[a] ?? 0) % 1);
  for (const i of byRemainder) {
    if (missing <= 0) break;
    floored[i] = (floored[i] ?? 0) + 1;
    missing -= 1;
  }
  return floored.map((t) => t / 10);
}

/** The same teams with each roster's minutes in whole tenths. */
export function wholeTenthsTeams(teams: TeamsFile): TeamsFile {
  return {
    ...teams,
    teams: teams.teams.map((team) => {
      const rounded = roundTeam(team.roster.map((slot) => slot.minutes));
      return { ...team, roster: team.roster.map((slot, i) => ({ ...slot, minutes: rounded[i] ?? slot.minutes })) };
    }),
  };
}

/** The fixture sample source, with the team files rounded to whole tenths. */
export function sampleTeams(options: SampleSourceOptions = {}): PageSource {
  const base = sampleSource(options);
  return { ...base, data: { ...base.data, loadTeams: async () => wholeTenthsTeams(await base.data.loadTeams()) } };
}
