import styles from "./SampleBanner.module.css";

/** The one line that tells a reader a test page's numbers are made up. */
export function SampleBanner() {
  return <p className={styles.banner}>Sample numbers, made up to test the look.</p>;
}
