import { problemSentence } from "@/components/ui/problemText";
import type { Problem } from "@/lib/results/types";

import styles from "./ProblemNote.module.css";

export interface ProblemNoteProps {
  readonly problem: Problem;
  /** The name to show for a player id. */
  readonly nameOf: (playerId: number) => string;
}

/** Says why there is no answer, in one sentence that also says how to fix it. */
export function ProblemNote({ problem, nameOf }: ProblemNoteProps) {
  return (
    <p className={styles.note} role="status">
      {problemSentence(problem, nameOf)}
    </p>
  );
}
