import nextCoreWebVitals from "eslint-config-next/core-web-vitals";
import nextTypescript from "eslint-config-next/typescript";

// Sample numbers and fixtures live under tests/. The site must never import them: a page built
// from them would show made-up numbers. Only the test pages (*.parts.tsx) may.
const SITE_FILES = ["app/**/*.{ts,tsx}", "components/**/*.{ts,tsx}", "lib/**/*.{ts,tsx}"];
const TEST_PAGE_FILES = ["app/**/*.parts.tsx"];

const config = [
  ...nextCoreWebVitals,
  ...nextTypescript,
  {
    files: SITE_FILES,
    ignores: TEST_PAGE_FILES,
    rules: {
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: ["@/tests/**", "**/tests/**", "**/fixtures/**"],
              message:
                "Test fixtures and sample numbers may only be imported by *.parts.tsx test pages.",
            },
          ],
        },
      ],
    },
  },
  {
    ignores: ["out/**", ".next/**", "node_modules/**", "next-env.d.ts"],
  },
];

export default config;
