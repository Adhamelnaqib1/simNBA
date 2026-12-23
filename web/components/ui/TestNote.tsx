import Link from "next/link";
import type { ReactNode } from "react";

import { tierWords } from "@/components/ui/words";
import type { Tier } from "@/lib/data/types";

import styles from "./TestNote.module.css";

export interface TestNoteProps {
  /** The data tiers the answer used, named in words. */
  readonly tiers: readonly Tier[];
  /** Optional extra text after the first sentence. Keep it free of numbers. */
  readonly children?: ReactNode;
}

/** Says what kind of answer this is, what it was built from, and links to how it was tested. */
export function TestNote({ tiers, children }: TestNoteProps) {
  return (
    <aside className={styles.note}>
      <p>
        <strong className={styles.lead}>This is an estimate.</strong>
        {tiers.length > 0 ? ` Built from ${tierWords(tiers)}.` : null}
      </p>
      {children === undefined ? null : <p>{children}</p>}
      <Link className={styles.link} href="/tested/">
        How it was tested
      </Link>
    </aside>
  );
}
