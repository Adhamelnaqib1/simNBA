"use client";

import { useLayoutEffect, useRef, useState } from "react";

/**
 * The width of an element in whole pixels, kept up to date as it resizes. The charts lay their
 * dots out for the real width, so a phone and a desk get the same arrangement at their own size.
 * `fallback` is used before the element is measured.
 */
export function useWidth<T extends HTMLElement>(fallback: number): [React.RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    const element = ref.current;
    if (element === null) return undefined;
    const measure = (): void => setWidth(Math.max(1, Math.round(element.clientWidth)));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}
