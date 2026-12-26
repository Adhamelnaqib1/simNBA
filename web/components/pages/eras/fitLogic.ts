/**
 * Words for the System fit page. The numbers are the file's own (meta.styleTest) and the engine's
 * factors; this file only says which way they point. "Worse" is the word for a positive difference
 * that clears 1.96 standard errors, the usual two-sided 95% line.
 */
import { plain, signed } from "@/components/ui/format";
import type { AnswerState } from "@/lib/results/useAnswer";
import type { Estimate } from "@/lib/results/types";
import { playerDetail } from "@/components/ui/playerDetail";
import type { Meta, Player } from "@/lib/data/types";

const CLEAR_Z = 1.96;

type StyleTest = Pick<Meta["styleTest"], "difference" | "z">;

/**
 * Which way the style test points, by the one rule used everywhere (as tests[].z): positive means
 * the model with team style is better. The real export has z -2.712, and style really lost.
 */
function direction(test: StyleTest): "worse" | "same" | "better" {
  if (test.z >= CLEAR_Z) return "better";
  if (test.z <= -CLEAR_Z) return "worse";
  return "same";
}

/** One plain sentence for the style test, worded by its sign and size. */
export function fitVerdict(test: StyleTest): string {
  const size = `${plain(Math.abs(test.difference), 3)}, ${plain(Math.abs(test.z), 1)} standard errors`;
  switch (direction(test)) {
    case "worse":
      return `Worse by ${size}.`;
    case "better":
      return `Better by ${size}.`;
    case "same":
      return `No clear difference: ${size}.`;
  }
}

/** The lead line of the page: the tool is not for picking players, and the sign says why. */
export function fitLead(test: StyleTest): string {
  const start = "Do not use this to pick players.";
  switch (direction(test)) {
    case "worse":
      return `${start} Adding team style made predictions worse than leaving it out, so no other tool uses it.`;
    case "same":
      return `${start} Adding team style made no clear difference to predictions, so no other tool uses it.`;
    case "better":
      return `${start} Adding team style made predictions better, but no other tool uses it yet.`;
  }
}

/** A factor as a change from no change: "no change", "+4%" or "−3%". */
export function fitValue(factor: number): string {
  if (factor === 1) return "no change";
  const percent = signed((factor - 1) * 100, 0);
  return percent === "0" ? "no change" : `${percent}%`;
}

/** The sign a shown change carries: "+", "\u2212", or none for "no change". */
function shownSign(text: string): string {
  if (text.startsWith("+")) return "+";
  return text.startsWith("\u2212") ? "\u2212" : "";
}

/**
 * Words for a range that may cover no change, so the reader does not take a small move for a real
 * one. Judged by the two ends as shown: a shown "no change", or ends of different signs, keeps them.
 */
export function rangeReading(range: Estimate): string | null {
  const ends = [fitValue(range.lo), fitValue(range.hi)];
  const showsNoChange = ends.includes("no change");
  const signsDiffer = shownSign(ends[0] ?? "") !== shownSign(ends[1] ?? "");
  return showsNoChange || signsDiffer ? "no clear change" : null;
}

/**
 * The picker line for a player in the System fit picker. Same as the team page's: a shared name
 * also gets the last season, so two players of one name read differently.
 */
export function fitPickerDetail(player: Player, nameIsShared: boolean): string {
  return `${playerDetail(player, nameIsShared)}, last played ${player.lastSeason}`;
}

/**
 * The players the system fit picker offers: only those the fit data has, since the fit is worked
 * out for them alone. Until that data has loaded, or when it failed, every player is offered.
 */
export function fitPickerPlayers<P extends { readonly id: number }>(
  players: readonly P[],
  fit: { readonly players: readonly { readonly playerId: number }[] } | null,
): P[] {
  if (fit === null) return [...players];
  const withData = new Set(fit.players.map((p) => p.playerId));
  return players.filter((p) => withData.has(p.id));
}

/**
 * The latest good answer: the ready one, or the one before it while a new one loads. It may be about
 * another team or player, so use it only for what does not depend on them, such as the data tiers;
 * whether its numbers may stay on screen is for keepsFitAnswer to say.
 */
export function latestValue<T>(state: AnswerState<T>): T | null {
  if (state.status === "ready") return state.value;
  if (state.status === "working") return state.previous?.value ?? null;
  return null;
}

/**
 * Whether an answer still on screen may stay dimmed while a new one loads: only for the same
 * player and the same team, so the old numbers never sit under another team's or player's name.
 */
export function keepsFitAnswer(previousKey: string, state: { readonly player: number | null; readonly team: number | null }): boolean {
  const parts = previousKey.split("&");
  return parts.includes(`p=${state.player}`) && parts.includes(`t=${state.team}`);
}

/** A display margin above the widest deviation, so no end sits on the edge of the scale. */
const SCALE_HEADROOM = 1.15;
/** The half-width of a scale with no deviation at all: a small, visible one. */
const MIN_HALF = 0.01;

/**
 * One scale for every row of both tables, symmetric around no change (1), wide enough for the
 * widest end. Shared, so the rows compare with one another by eye.
 */
export function fitDomain(rows: readonly { readonly factor: Estimate }[]): [number, number] {
  const widest = rows.reduce(
    (most, { factor }) =>
      Math.max(most, Math.abs(factor.lo - 1), Math.abs(factor.hi - 1), Math.abs(factor.point - 1)),
    0,
  );
  const half = widest > 0 ? widest * SCALE_HEADROOM : MIN_HALF;
  return [1 - half, 1 + half];
}
