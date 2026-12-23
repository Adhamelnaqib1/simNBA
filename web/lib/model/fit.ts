/**
 * System fit: how a player's role shares and a team's style axes move his stat. A port of the
 * factor model in simnba.system_factors: w = exp(sum over terms of beta * p_role * axis). The
 * factor is compared against a team of average style (all axes 0), not against the player's own
 * team or his recorded rate. The range is the 2.5th and 97.5th percentiles of the same factor over
 * the bootstrap draws, with numpy's linear interpolation. The point comes from the fitted beta, not
 * from the draws, so it need not lie inside the range.
 */
import type { FitFile, FitStat } from "@/lib/data/types";
import type { FitAnswer, Estimate } from "@/lib/results/types";

/** The percentiles of the bootstrap draws that bound the range, as in system_factors. */
const LOW_PERCENT = 2.5;
const HIGH_PERCENT = 97.5;

/**
 * The style factors of one player on one team, one per stat. Returns null when the player or
 * the team is not in the file. Throws RangeError when the file's shapes disagree: a draw or beta
 * list that does not match the terms, or role shares or axis scores of the wrong length.
 */
export function fitFactors(
  file: FitFile,
  playerId: number,
  teamId: number,
): FitAnswer["stats"] | null {
  const player = file.players.find((p) => p.playerId === playerId);
  const team = file.teams.find((t) => t.teamId === teamId);
  if (player === undefined || team === undefined) return null;
  if (player.roles.length !== file.roles.length) {
    throw new RangeError(
      `player ${playerId} has ${player.roles.length} role shares, need ${file.roles.length}`,
    );
  }
  if (team.o.length !== file.axes.o.length || team.d.length !== file.axes.d.length) {
    throw new RangeError(`team ${teamId} has the wrong number of style axes`);
  }
  return file.stats.map((stat) => fitStat(stat, player.roles, team));
}

function fitStat(
  stat: FitStat,
  roles: readonly number[],
  team: { readonly o: readonly number[]; readonly d: readonly number[] },
): FitAnswer["stats"][number] {
  const axes = stat.side === "o" ? team.o : team.d;
  // Each term's linear predictor weight is p_role * axis; the factor is exp(beta . weight).
  const weights = stat.terms.map(
    ({ role, axis }) => atIndex(roles, role, "role share") * atIndex(axes, axis, "axis score"),
  );
  if (stat.beta.length !== weights.length) {
    throw new RangeError(`${stat.stat} has ${stat.beta.length} betas for ${weights.length} terms`);
  }
  const point = factorOf(stat.beta, weights, stat.stat);
  const factors = stat.draws.map((draw) => {
    if (draw.length !== weights.length) {
      throw new RangeError(
        `${stat.stat} has a draw with ${draw.length} values for ${weights.length} terms`,
      );
    }
    return factorOf(draw, weights, stat.stat);
  });
  // The exporter drops and counts failed replicates, so every draw here is a usable number.
  const sorted = factors.sort((a, b) => a - b);
  if (sorted.length === 0) throw new RangeError(`${stat.stat} has no bootstrap draws`);
  const factor: Estimate = {
    point,
    lo: percentile(sorted, LOW_PERCENT),
    hi: percentile(sorted, HIGH_PERCENT),
  };
  return { stat: stat.stat, side: stat.side, factor };
}

/** exp(coef . weight), which must be finite: a NaN or infinite coefficient is a data error. */
function factorOf(coef: readonly number[], weights: readonly number[], stat: string): number {
  const value = Math.exp(dot(coef, weights));
  if (!Number.isFinite(value)) throw new RangeError(`${stat} has a factor that is not finite`);
  return value;
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a.reduce((acc, x, k) => acc + x * atIndex(b, k, "dot product"), 0);
}

/** numpy.percentile with linear interpolation, for an ascending non-empty array. */
function percentile(sorted: readonly number[], q: number): number {
  const position = (q / 100) * (sorted.length - 1);
  const below = Math.floor(position);
  const above = Math.ceil(position);
  const low = atIndex(sorted, below, "percentile");
  const high = atIndex(sorted, above, "percentile");
  return low + (position - below) * (high - low);
}

function atIndex(values: readonly number[], k: number, what: string): number {
  const value = values[k];
  if (value === undefined) throw new RangeError(`${what} has no entry ${k}`);
  return value;
}
