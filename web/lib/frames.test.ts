import { describe, expect, it } from "vitest";
import { RATES, contactAt } from "./frames";

describe("contactAt", () => {
  it("has one more tick than frames in the window", () => {
    expect(contactAt(30).ticks).toBe(8); expect(contactAt(240).ticks).toBe(61);
  });
  it("gets finer as frame rate rises, and edge uncertainty shrinks with it", () => {
    const e = RATES.map((r) => contactAt(r).edgeMs);
    expect([...e].sort((a, b) => b - a)).toEqual(e);
    expect(contactAt(30).frames).toBe(3); expect(contactAt(240).frames).toBe(24);
  });
  it("stays near the true 98 ms, off by at most one frame per edge", () => {
    for (const r of RATES) { const c = contactAt(r); expect(Math.abs(c.measuredMs - 98)).toBeLessThanOrEqual(2 * c.frameMs); }
  });
});
