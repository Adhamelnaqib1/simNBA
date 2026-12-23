/**
 * How numbers are written on the site. One rule everywhere: the minus sign is a real minus
 * (U+2212), never a hyphen, and a value that rounds to zero is written without a sign, so the
 * site never shows "-0.0". Rounding is half away from zero, the way people round by hand.
 */

const MINUS = "\u2212";
/** Added before rounding so that a decimal edge such as 0.15 rounds up despite binary floats. */
const EDGE_NUDGE = 1e-9;

function assertFinite(x: number): void {
  if (!Number.isFinite(x)) throw new RangeError(`Cannot write ${x} as a number`);
}

/** The absolute value to `digits` places, as text, plus whether it rounds to zero. */
function body(x: number, digits: number): { text: string; isZero: boolean } {
  assertFinite(x);
  const scale = 10 ** digits;
  const units = Math.round(Math.abs(x) * scale + EDGE_NUDGE);
  return { text: (units / scale).toFixed(digits), isZero: units === 0 };
}

/** A number with a real minus sign and no plus sign: 115.3, −4.4, 0.0. */
export function plain(x: number, digits = 1): string {
  const { text, isZero } = body(x, digits);
  return x < 0 && !isZero ? `${MINUS}${text}` : text;
}

/** A number with a plus or a real minus sign: +7.4, −0.7, 0.0. Zero never gets a sign. */
export function signed(x: number, digits = 1): string {
  const { text, isZero } = body(x, digits);
  if (isZero) return text;
  return x < 0 ? `${MINUS}${text}` : `+${text}`;
}

/** A fraction written as a whole percentage: 0.234 becomes 23%. */
export function percent(x: number, digits = 0): string {
  return `${plain(x * 100, digits)}%`;
}

/**
 * A share written as a whole percentage. Only an exact 0 or 1 reads 0% or 100%; a share that
 * rounds to either reads "under 1%" or "over 99%", so the page never says a thing is impossible
 * or certain when it is not.
 */
export function sharePercent(x: number): string {
  if (x <= 0) return "0%";
  if (x >= 1) return "100%";
  const shown = Math.round(x * 100);
  if (shown === 0) return "under 1%";
  if (shown === 100) return "over 99%";
  return `${shown}%`;
}

/** Both ends of a likely range in one format: "0.0 to +13.9". */
export function span(lo: number, hi: number, format: (x: number) => string): string {
  return `${format(lo)} to ${format(hi)}`;
}

/** A whole count with thousands separators: 2,000 games. */
export function count(n: number): string {
  return plain(n, 0).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
