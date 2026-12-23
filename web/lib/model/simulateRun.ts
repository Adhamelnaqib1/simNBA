/**
 * What the worker runs for one request: the simulator with U(L) built from the usage table and
 * the curve, which a message cannot carry as a function. Kept apart from the worker's message
 * wiring so that it can be tested without a Worker.
 */
import type { UsageCurve } from "@/lib/data/types";

import { simulate } from "./simulate";
import type { SimInput } from "./simulate";
import type { SimReply, SimRequest } from "./simulateClient";
import { usageOfFive } from "./usage";

/** Usage and shot share by player id. A NaN in either is a missing value, as NaN is in Python. */
export type UsageTable = ReadonlyMap<number, { usg: number; shot: number }>;

function orNull(value: number): number | null {
  return Number.isNaN(value) ? null : value;
}

/**
 * U(L) for a five given by player id. A player with no usage row, or a missing usage or shot
 * share, makes the five missing and its U is 0: nothing is imputed (simulator.py,
 * usage_adjustment, the `known` mask and the zeros it leaves).
 */
export function usageAdjustmentFor(
  usage: UsageTable,
  curve: UsageCurve,
): (five: readonly number[]) => number {
  return (five) => {
    const players = five.map((pid) => {
      const row = usage.get(pid);
      return row === undefined
        ? { usg: null, shot: null }
        : { usg: orNull(row.usg), shot: orNull(row.shot) };
    });
    const result = usageOfFive(curve, players);
    return result === null ? 0 : result.effect;
  };
}

/** Runs one request. A rejected input comes back as an error reply, never as a throw. */
export function runSimulation(request: SimRequest): SimReply {
  try {
    const input: SimInput = request.input;
    const answer = simulate(input, usageAdjustmentFor(input.usage, input.curve));
    return { answer };
  } catch (error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) };
  }
}
