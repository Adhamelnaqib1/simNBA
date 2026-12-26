import nextCoreWebVitals from "eslint-config-next/core-web-vitals";
import nextTypescript from "eslint-config-next/typescript";

// Sample numbers and fixtures live under tests/. The site must never import them: a page built
// from them would show made-up numbers. Only the test pages (*.parts.tsx) may. The same goes for
// the test pages' own files (*.parts), which hold the sample wiring a site page must not reach.
const SITE_FILES = ["app/**/*.{ts,tsx}", "components/**/*.{ts,tsx}", "lib/**/*.{ts,tsx}"];
const TEST_PAGE_FILES = ["app/**/*.parts.tsx"];
const LEAK_MESSAGE =
  "Test fixtures, sample numbers and test-page files may only be used by *.parts.tsx test pages.";
// A dynamic import() path that names a test folder, a fixture or a *.parts file is the same leak
// as a static one. The regex is checked on the literal path, or on each piece of a template path.
const LEAK_PATH = String.raw`/(tests\/|fixtures\/|\.parts$)/`;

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
              group: ["@/tests/**", "**/tests/**", "**/fixtures/**", "**/*.parts", "**/*.parts.*"],
              message: LEAK_MESSAGE,
            },
          ],
        },
      ],
      "no-restricted-syntax": [
        "error",
        {
          selector: `ImportExpression > Literal[value=${LEAK_PATH}]`,
          message: LEAK_MESSAGE,
        },
        {
          selector: `ImportExpression > TemplateLiteral > TemplateElement[value.raw=${LEAK_PATH}]`,
          message: LEAK_MESSAGE,
        },
      ],
    },
  },
  {
    ignores: ["out/**", ".next/**", "node_modules/**", "next-env.d.ts"],
  },
];

export default config;
