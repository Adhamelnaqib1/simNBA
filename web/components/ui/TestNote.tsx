import Link from "next/link";
import type { ReactNode } from "react";

import { tierWords } from "@/components/ui/words";
import type { Tier } from "@/lib/data/types";

import styles from "./TestNote.module.css";

export interface TestNoteProps {
  /** The data tiers the answer used, named in words. */
  readonly tiers: readonly Tier[];
  /**
   * The first season the one rating covers, from meta.json. Pages that show a player's rating
   * pass it; pages that show no rating (System fit, Era machine, the testing page) leave it out.
   */
  readonly ratingFrom?: string;
  /** Optional extra text after the first sentence. Keep it free of numbers. */
  readonly children?: ReactNode;
  /** Where the link to the testing page goes: a section of it, when a page names one. */
  readonly testedHref?: string;
}

/** Says what kind of answer this is, what it was built from, and links to how it was tested. */
export function TestNote({ tiers, ratingFrom, children, testedHref = "/tested/" }: TestNoteProps) {
  return (
    <aside className={styles.note}>
      <p>
        <strong className={styles.lead}>This is an estimate.</strong>
        {tiers.length > 0 ? ` Built from ${tierWords(tiers)}.` : null}
        {ratingFrom === undefined ? null : (
          <>
            {" "}
            One rating covers all of a player&apos;s seasons since{" "}
            <span className={styles.season}>{ratingFrom}</span>. Age is not counted.
          </>
        )}
      </p>
      {children === undefined ? null : <p>{children}</p>}
      <Link className={styles.link} href={testedHref}>
        How it was tested
      </Link>
    </aside>
  );
}
