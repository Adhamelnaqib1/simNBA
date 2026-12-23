/**
 * Words for the System fit verdict. The numbers are the file's own (meta.styleTest); this only says
 * which way they point. "Worse" is the word for a positive difference that clears 1.96 standard
 * errors, the usual two-sided 95% line.
 */
import { plain } from "@/components/ui/format";
import type { Meta } from "@/lib/data/types";

const CLEAR_Z = 1.96;

/** One plain sentence for the style test, worded by its sign and size. */
export function fitVerdict(test: Pick<Meta["styleTest"], "difference" | "z">): string {
  const size = `${plain(Math.abs(test.difference), 3)}, ${plain(Math.abs(test.z), 1)} standard errors`;
  if (test.z >= CLEAR_Z) return `Worse by ${size}.`;
  if (test.z <= -CLEAR_Z) return `Better by ${size}.`;
  return `No clear difference: ${size}.`;
}
