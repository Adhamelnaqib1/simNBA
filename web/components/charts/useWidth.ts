"use client";

import { useCallback, useLayoutEffect, useState } from "react";

/**
 * The width of an element in whole pixels, kept up to date as it resizes. The charts lay their
 * dots out for the real width, so a phone and a desk get the same arrangement at their own size.
 * Returns a ref to attach and the width. `fallback` is used until the element is measured.
 *
 * A hidden element measures 0, which is not a width: the last real width is kept. The element is
 * tracked as state, so a plot that is unmounted and mounted again (the table view) is measured
 * again instead of watched through the old node.
 */
export function useWidth<T extends HTMLElement>(
  fallback: number,
): [(node: T | null) => void, number] {
  const [element, setElement] = useState<T | null>(null);
  const [width, setWidth] = useState(fallback);
  const ref = useCallback((node: T | null) => setElement(node), []);
  useLayoutEffect(() => {
    if (element === null) return undefined;
    const measure = (): void => {
      const measured = Math.round(element.clientWidth);
      if (measured > 0) setWidth(measured);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [element]);
  return [ref, width];
}
