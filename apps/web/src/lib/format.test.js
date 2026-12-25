import { describe, expect, it } from "vitest";
import { parseApiDate } from "./format.js";

describe("parseApiDate", () => {
  it("reads a zone-less value as UTC", () => {
    expect(parseApiDate("2026-12-25T20:11:12").toISOString()).toBe("2026-12-25T20:11:12.000Z");
  });
  it("keeps an explicit zone", () => {
    expect(parseApiDate("2026-12-25T23:11:12+03:00").toISOString()).toBe("2026-12-25T20:11:12.000Z");
    expect(parseApiDate("2026-12-25T20:11:12Z").toISOString()).toBe("2026-12-25T20:11:12.000Z");
  });
  it("returns null for nothing or garbage", () => {
    expect(parseApiDate(null)).toBeNull();
    expect(parseApiDate("not a date")).toBeNull();
  });
});
