import { describe, expect, it } from "vitest";

import { cityName } from "@/components/ui/teamCity";

describe("cityName", () => {
  it("reads the two Los Angeles teams by their city and nickname, whichever spelling the data uses", () => {
    expect(cityName({ city: "Los Angeles", name: "Lakers" })).toBe("LA Lakers");
    expect(cityName({ city: "LA", name: "Lakers" })).toBe("LA Lakers");
    expect(cityName({ city: "LA", name: "Clippers" })).toBe("LA Clippers");
    expect(cityName({ city: "Los Angeles", name: "Clippers" })).toBe("LA Clippers");
  });

  it("gives every other team its city as it is", () => {
    expect(cityName({ city: "Halvard", name: "Tides" })).toBe("Halvard");
    expect(cityName({ city: "Boston", name: "Celtics" })).toBe("Boston");
    expect(cityName({ city: "New York", name: "Knicks" })).toBe("New York");
  });
});
