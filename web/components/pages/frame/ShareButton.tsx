"use client";

import { useEffect, useState } from "react";

import { Button } from "@/components/ui/Button";
import sr from "@/components/ui/srOnly.module.css";
import { flushLink } from "@/lib/state/useLinkState";

import styles from "./ShareButton.module.css";

const COPIED_MS = 2000;
const REFUSED_TEXT = "Copy the address from your browser's address bar.";

/** Copies the address of this page. The state in it is written first, so the copy holds what is on screen. */
export function ShareButton() {
  const [status, setStatus] = useState<"ready" | "copied" | "refused">("ready");

  useEffect(() => {
    if (status !== "copied") return undefined;
    const timer = setTimeout(() => setStatus("ready"), COPIED_MS);
    return () => clearTimeout(timer);
  }, [status]);

  async function copy(): Promise<void> {
    flushLink();
    try {
      await navigator.clipboard.writeText(window.location.href);
      setStatus("copied");
    } catch {
      setStatus("refused");
    }
  }

  const copied = status === "copied";
  return (
    <div className={styles.share}>
      <Button onPress={() => void copy()}>{copied ? "Link copied" : "Copy link"}</Button>
      <p role="status" className={copied || status === "ready" ? sr.srOnly : styles.refused}>
        {copied ? "Link copied" : status === "refused" ? REFUSED_TEXT : ""}
      </p>
    </div>
  );
}
