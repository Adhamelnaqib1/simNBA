import type { Metadata } from "next";
import Link from "next/link";

// Test pages show made-up numbers. They are kept out of search and out of the normal build.
export const metadata: Metadata = {
  title: "Test pages with sample numbers",
  robots: "noindex",
};

const TEST_PAGES: readonly (readonly [href: string, label: string])[] = [
  ["/parts/board/", "Magnet board"],
  ["/parts/ui/", "Range mark, dot field, histogram, picker and notes"],
  ["/parts/team/", "Team builder"],
  ["/parts/swap/", "Player swap"],
  ["/parts/simulator/", "Simulator"],
  ["/parts/season/", "Season simulator"],
  ["/parts/trade/", "Trade lab"],
  ["/parts/eras/", "Era machine"],
  ["/parts/fit/", "System fit"],
  ["/parts/tested/", "How it was tested"],
  ["/parts/answers/", "Answer hook (wiring test)"],
  ["/parts/frame/", "Shared frame: link, answers, data and share"],
];

export default function TestPagesList() {
  return (
    <>
      <h1>Test pages with sample numbers</h1>
      <p>These pages show made-up numbers, to build and test the look. They are not part of the site.</p>
      <ul>
        {TEST_PAGES.map(([href, label]) => (
          <li key={href}>
            <Link href={href}>{label}</Link>
          </li>
        ))}
      </ul>
    </>
  );
}
