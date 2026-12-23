import { expect, test } from "@playwright/test";

import { failData, useFixtureData } from "./data";

test("the fixture data answers meta.json, and a failure is served once before it answers", async ({
  page,
}) => {
  await useFixtureData(page);
  await failData(page, "meta.json", 1);
  await page.goto("/");

  const first = await page.evaluate(async () => {
    try {
      const response = await fetch("/data/meta.json");
      return { status: response.status };
    } catch {
      return { status: "failed" };
    }
  });
  expect(first).toEqual({ status: "failed" });

  const second = await page.evaluate(async () => {
    const response = await fetch("/data/meta.json");
    const body: unknown = await response.json();
    return { status: response.status, body };
  });
  expect(second.status).toBe(200);
  expect(second.body).toMatchObject({ version: 1, latestSeason: "2025-26" });
});
