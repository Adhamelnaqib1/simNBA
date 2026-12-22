import styles from "./board.module.css";
import { cx } from "./cx";
import { cutText, positionText } from "./labels";
import type { BoardPlayer } from "./types";

// Tags are cut so that the nearest two tags on a board never touch at 320px.
const COURT_TAG_LIMIT = 12;
const SMALL_COURT_TAG_LIMIT = 10;
const TRAY_TAG_LIMIT = 16;

/** How a magnet is drawn where it sits: on a tray or a court, and small or full size. */
export interface Look {
  tray: boolean;
  small: boolean;
}

/** The tag text a magnet shows, cut to what fits its place on the board. */
export function tagText(player: BoardPlayer, tags: ReadonlyMap<number, string>, look: Look): string {
  const limit = look.tray ? TRAY_TAG_LIMIT : look.small ? SMALL_COURT_TAG_LIMIT : COURT_TAG_LIMIT;
  return cutText(tags.get(player.id) ?? player.name, limit);
}

interface FaceProps {
  player: BoardPlayer;
  tag: string;
  tray: boolean;
}

/**
 * The disc, the tag and, for an unrated tray magnet, the words "no rating". The place and the drag
 * layer both draw it, so a magnet in the air looks like the magnet it came from.
 */
export function MagnetFace({ player, tag, tray }: FaceProps) {
  const position = positionText(player.pos);
  return (
    <>
      <span
        className={cx(styles.disc, position.two && styles.two, !player.rated && styles.unrated)}
        data-disc
        aria-hidden="true"
      >
        {player.rated ? position.text : ""}
      </span>
      <span className={styles.tag} aria-hidden="true">
        {tag}
      </span>
      {tray && !player.rated ? (
        <span className={styles.norating} aria-hidden="true">
          no rating
        </span>
      ) : null}
    </>
  );
}
