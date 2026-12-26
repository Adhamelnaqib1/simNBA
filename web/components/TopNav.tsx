"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useLayoutEffect, useRef, useState, type FocusEvent } from "react";

interface NavItem {
  label: string;
  href: string;
}

const TOOLS: readonly NavItem[] = [
  { label: "Team builder", href: "/" },
  { label: "Player swap", href: "/swap/" },
  { label: "System fit", href: "/fit/" },
  { label: "Era machine", href: "/eras/" },
  { label: "Simulator", href: "/simulator/" },
  { label: "Season simulator", href: "/season/" },
  { label: "Trade lab", href: "/trade/" },
];

// Set apart at the end of the list, so it is not one of the seven tools.
const TESTING: NavItem = { label: "How it was tested", href: "/tested/" };

/** Which ends of the nav have links hidden past them. */
interface Edges {
  start: boolean;
  end: boolean;
}

const NO_EDGES: Edges = { start: false, end: false };

/** Reads which ends of the scrolling nav hide links. Sub-pixel scroll positions are rounded. */
function readEdges(nav: HTMLElement): Edges {
  const hidden = nav.scrollWidth - nav.clientWidth;
  return { start: nav.scrollLeft > 0.5, end: nav.scrollLeft < hidden - 0.5 };
}

/** A hairline and a small chevron on the nav's edge, pointing at the links hidden past it. */
function ScrollHint({ edge }: { edge: "start" | "end" }) {
  return (
    <span className={`nav-hint nav-hint-${edge}`} data-nav-hint={edge} aria-hidden="true">
      <svg viewBox="0 0 12 12" width="12" height="12" focusable="false">
        <path d={edge === "start" ? "M8 2 4 6l4 4" : "M4 2l4 4-4 4"} />
      </svg>
    </span>
  );
}

/** Compares paths with and without the trailing slash the static export adds. */
function samePage(a: string, b: string): boolean {
  const trim = (path: string): string => (path.length > 1 ? path.replace(/\/$/, "") : path);
  return trim(a) === trim(b);
}

export default function TopNav() {
  const pathname = usePathname();
  const navRef = useRef<HTMLElement>(null);
  const [edges, setEdges] = useState<Edges>(NO_EDGES);

  // On a narrow screen the list scrolls sideways; bring the current tool into view.
  useLayoutEffect(() => {
    const current = navRef.current?.querySelector<HTMLAnchorElement>('[aria-current="page"]');
    current?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [pathname]);

  // Which ends hide links, kept current on scroll and on resize. The effect runs after
  // hydration, so the server-rendered page has no hints until then. Links can grow wider while
  // the nav keeps its size (a font or letter-spacing arriving late), so the list is watched as
  // well as the nav: its width follows its links, which is what the nav's scroll width counts.
  useLayoutEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const list = nav.querySelector("ul");
    // Keep the previous state when no edge moved, so a scroll that changes nothing does not
    // re-render.
    const update = (): void => {
      const next = readEdges(nav);
      setEdges((previous) =>
        previous.start === next.start && previous.end === next.end ? previous : next,
      );
    };
    update();
    nav.addEventListener("scroll", update, { passive: true });
    const observer = new ResizeObserver(update);
    observer.observe(nav);
    if (list) observer.observe(list);
    return () => {
      nav.removeEventListener("scroll", update);
      observer.disconnect();
    };
  }, []);

  // Chrome does not scroll to a keyboard-focused link that is already partly visible, so a
  // link can sit half off the edge. Only keyboard focus (:focus-visible) scrolls, so a mouse
  // press does not make the nav jump. Focus events bubble in React, so one handler on the nav
  // sees every link.
  const bringIntoView = (event: FocusEvent<HTMLElement>): void => {
    const target = event.target;
    if (target instanceof HTMLAnchorElement && target.matches(":focus-visible")) {
      target.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  };

  const renderLink = (item: NavItem) => {
    const current = samePage(pathname, item.href);
    return (
      <Link
        href={item.href}
        aria-current={current ? "page" : undefined}
      >
        {item.label}
      </Link>
    );
  };

  return (
    <header className="top">
      <div className="wrap">
        <Link href="/" className="logo">
          simNBA
        </Link>
        <div className="nav-frame">
          <nav aria-label="Tools" ref={navRef} onFocus={bringIntoView}>
            <ul>
              {TOOLS.map((item) => (
                <li key={item.href}>{renderLink(item)}</li>
              ))}
              <li className="tested">
                {renderLink(TESTING)}
              </li>
            </ul>
          </nav>
          {/* Decoration only: out of the tab order and the accessibility tree, and it takes
              no clicks. */}
          {edges.start && <ScrollHint edge="start" />}
          {edges.end && <ScrollHint edge="end" />}
        </div>
      </div>
    </header>
  );
}
