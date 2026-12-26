import type { Metadata } from "next";

import { BoardCases } from "./BoardCases";

// Test pages show made-up numbers. They are kept out of search and out of the normal build.
export const metadata: Metadata = {
  title: "Magnet board, sample numbers",
  robots: "noindex",
};

export default function BoardTestPage() {
  return (
    <>
      <h1>Magnet board</h1>
      <p>Sample numbers. Made-up players and teams, to test the board. Not part of the site.</p>
      <BoardCases />
    </>
  );
}
