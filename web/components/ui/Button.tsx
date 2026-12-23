"use client";

import { Button as AriaButton, type ButtonProps as AriaButtonProps } from "react-aria-components";

import styles from "./Button.module.css";

export interface ButtonProps extends Omit<AriaButtonProps, "className"> {
  /** "main" is the one action of a screen; "quiet" is every other button. */
  readonly variant?: "quiet" | "main";
}

/** A button with the site's states: hover, pressed, focus ring and disabled. */
export function Button({ variant = "quiet", ...props }: ButtonProps) {
  const className = variant === "main" ? styles.main : styles.quiet;
  return <AriaButton {...props} className={`${styles.button} ${className}`} />;
}
