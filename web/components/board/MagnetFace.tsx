import styles from "./board.module.css";
import { cx } from "./cx";
import { positionText } from "./labels";
import type { TagSide } from "./spots";
import type { BoardPlayer } from "./types";

/** The tag text a magnet shows. The whole name is always in the page; CSS cuts it where it must. */
export function tagText(player: BoardPlayer, tags: ReadonlyMap<number, string>): string {
  return tags.get(player.id) ?? player.name;
}

interface FaceProps {
  player: BoardPlayer;
  tag: string;
  /** Which side the name hangs from on a court. */
  align?: TagSide;
  /**
   * True while this magnet is in the air. The disc stays an empty ring and the name is hidden, but
   * both stay mounted: a touch that started on them must keep its target, or the drag dies.
   */
  lifted?: boolean;
}

/**
 * The disc with the player's position on it, and the name under it. An unrated player's tag also has
 * the words "no rating" under the name. The place and the drag layer both draw it, so a magnet in
 * the air looks like the magnet it came from.
 */
export function MagnetFace({ player, tag, align = "centre", lifted = false }: FaceProps) {
  const position = positionText(player.pos);
  return (
    <>
      <span
        className={cx(styles.disc, position.two && styles.two, (!player.rated || lifted) && styles.unrated)}
        data-disc
        aria-hidden="true"
      >
        {lifted ? null : position.text}
      </span>
      <span
        className={cx(
          styles.label,
          align === "end" && styles.alignEnd,
          lifted && styles.away,
        )}
        aria-hidden="true"
      >
        <span className={styles.tag} data-tag="">
          {tag}
          {player.rated ? null : (
            <>
              <br />
              <span className={styles.norating}>no rating</span>
            </>
          )}
        </span>
      </span>
    </>
  );
}
