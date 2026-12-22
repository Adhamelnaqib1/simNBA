import type { Metadata } from "next";
import { Albert_Sans, Saira_Condensed } from "next/font/google";
import type { ReactNode } from "react";
import TopNav from "@/components/TopNav";
import "./tokens.css";
import "./globals.css";

// next/font downloads both families at build time and serves them from this site.
const albertSans = Albert_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-albert-sans",
  display: "swap",
});

const sairaCondensed = Saira_Condensed({
  subsets: ["latin"],
  weight: ["600", "700"],
  variable: "--font-saira-condensed",
  display: "swap",
});

export const metadata: Metadata = {
  title: {
    default: "simNBA",
    template: "%s, simNBA",
  },
  description:
    "Move players on a coach's magnet board and see how sure the answer is, with the likely range shown.",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en" className={`${albertSans.variable} ${sairaCondensed.variable}`}>
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <TopNav />
        <main id="main" className="wrap" tabIndex={-1}>
          {children}
        </main>
      </body>
    </html>
  );
}
