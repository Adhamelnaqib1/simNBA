"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef } from "react";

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
  { label: "Trade lab", href: "/trade/" },
];

// Set apart at the end of the list, so it is not one of the six tools.
const TESTING: NavItem = { label: "How it was tested", href: "/tested/" };

/** Compares paths with and without the trailing slash the static export adds. */
function samePage(a: string, b: string): boolean {
  const trim = (path: string): string => (path.length > 1 ? path.replace(/\/$/, "") : path);
  return trim(a) === trim(b);
}

export default function TopNav() {
  const pathname = usePathname();
  const navRef = useRef<HTMLElement>(null);

  // On a narrow screen the list scrolls sideways; bring the current tool into view.
  useEffect(() => {
    const current = navRef.current?.querySelector<HTMLAnchorElement>('[aria-current="page"]');
    current?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [pathname]);

  // Chrome does not scroll to a keyboard-focused link that is already partly visible, so a
  // link can sit half off the edge. Only keyboard focus (:focus-visible) scrolls, so a mouse
  // press does not make the nav jump.
  useEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const bringIntoView = (event: FocusEvent): void => {
      const target = event.target;
      if (target instanceof HTMLAnchorElement && target.matches(":focus-visible")) {
        target.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    };
    nav.addEventListener("focusin", bringIntoView);
    return () => nav.removeEventListener("focusin", bringIntoView);
  }, []);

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
        <nav aria-label="Tools" ref={navRef}>
          <ul>
            {TOOLS.map((item) => (
              <li key={item.href}>{renderLink(item)}</li>
            ))}
            <li className="tested">
              {renderLink(TESTING)}
            </li>
          </ul>
        </nav>
      </div>
    </header>
  );
}
