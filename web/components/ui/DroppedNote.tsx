import styles from "./DroppedNote.module.css";

export interface DroppedItem {
  readonly text: string;
  /** The player the item is about, when there is one. */
  readonly playerName?: string;
}

export interface DroppedNoteProps {
  readonly items: readonly DroppedItem[];
}

/** What a shared link left out, so the reader knows the page is not the one they were sent. */
export function DroppedNote({ items }: DroppedNoteProps) {
  if (items.length === 0) return null;
  return (
    <section className={styles.note} aria-label="Left out of the shared link">
      <p>The shared link left out:</p>
      <ul className={styles.list}>
        {items.map((item, index) => (
          <li key={`${index}-${item.text}`}>
            {item.playerName === undefined ? item.text : `${item.playerName}: ${item.text}`}
          </li>
        ))}
      </ul>
    </section>
  );
}
