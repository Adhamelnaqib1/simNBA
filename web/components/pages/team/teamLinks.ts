/**
 * The links from the Team builder's board to the two simulators. Each carries the team, its year,
 * every minute and, on the Season simulator, the floor, so the page it opens plays the same team.
 */
import { DEFAULT_SEED, encodeSeason, encodeSim, type TeamState } from "@/lib/state/url";

/** A link's words, and the address it opens. */
export interface PlayLink {
  readonly label: string;
  readonly href: string;
}

/**
 * The Simulator with the built team on its home side. The away side is left out of the link, so the
 * page starts it on its usual default opponent, never on the built team's franchise.
 */
export function simulatorLinkOf(state: TeamState): string {
  const sim = encodeSim({
    home: { team: state.team, season: state.season, slots: state.slots },
    away: { team: null, season: null, slots: [] },
    seed: DEFAULT_SEED,
  });
  return `/simulator/?${sim}`;
}

/**
 * The Season simulator playing the built team in its own year. The team it replaces is left out, so
 * the page takes the built team's own team of that year.
 */
export function seasonLinkOf(state: TeamState): string {
  const season = encodeSeason({
    team: state.team,
    season: state.season,
    slots: state.slots,
    floor: state.floor,
    in: state.season,
    replaces: null,
    seed: DEFAULT_SEED,
  });
  return `/season/?${season}`;
}

/** The two links, in the order the page shows them. */
export function playLinkOf(state: TeamState): readonly PlayLink[] {
  return [
    { label: "Play this team in the Simulator", href: simulatorLinkOf(state) },
    { label: "Play a season with this team", href: seasonLinkOf(state) },
  ];
}
