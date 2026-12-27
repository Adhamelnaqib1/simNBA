/**
 * Seeded uniform generator: xoshiro128** (Blackman and Vigna, 2018). It has a 128-bit state and
 * period 2^128 - 1, and passes the BigCrush suite. Its numbers cannot equal numpy's; the simulator
 * only has to agree with the Python results within Monte Carlo error.
 *
 * Each (seed, stream) pair gives its own state, so the home lineups, the away lineups and the
 * game outcomes of one run can be drawn from separate streams.
 */

export interface Rng {
  /** The next uniform on [0, 1). */
  next(): number;
}

const TWO_TO_THE_32 = 4294967296;

/** A 32-bit finaliser (the MurmurHash3 mix) used to spread the seed over the four state words. */
function mix32(value: number): number {
  let x = value >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
  return (x ^ (x >>> 16)) >>> 0;
}

/**
 * Creates the generator for ``seed`` and ``stream``. The seed must be an integer in [0, 2^32);
 * anything else throws a RangeError rather than being silently truncated.
 */
export function createRng(seed: number, stream: number): Rng {
  if (!Number.isInteger(seed) || seed < 0 || seed >= TWO_TO_THE_32) {
    throw new RangeError(`seed must be an integer in [0, 2^32), got ${seed}`);
  }
  if (!Number.isInteger(stream) || stream < 0) {
    throw new RangeError(`stream must be a non-negative integer, got ${stream}`);
  }
  // The four state words are filled from this one 32-bit base, so distinct (seed, stream) pairs
  // can share a base and therefore a stream. The streams one run uses never do: a game uses 0 to 2
  // (the simulator's lineups and outcomes) and a season uses 0 to 3 (draws, misses, game noise and
  // tie-breaks). For one seed their bases differ, and the finaliser is a bijection.
  const base = mix32(seed) ^ mix32(Math.imul(stream + 1, 0x9e3779b9));
  const words = [1, 2, 3, 4].map((k) => mix32(base + Math.imul(k, 0x6a09e667)));
  const allZero = words.every((word) => word === 0); // the all-zero state is a fixed point
  let s0 = allZero ? 1 : (words[0] ?? 1);
  let s1 = words[1] ?? 2;
  let s2 = words[2] ?? 3;
  let s3 = words[3] ?? 4;

  return {
    next(): number {
      const result = Math.imul(rotl(Math.imul(s1, 5), 7), 9) >>> 0;
      const t = s1 << 9;
      s2 ^= s0;
      s3 ^= s1;
      s1 ^= s2;
      s0 ^= s3;
      s2 ^= t;
      s3 = rotl(s3, 11);
      return result / TWO_TO_THE_32;
    },
  };
}

function rotl(x: number, k: number): number {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}
