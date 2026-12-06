import { describe, expect, it } from "vitest";
import { fmtMetric, calibrationProblem, metricRows, pointInRect, stripGeometry, toVideoPx } from "./logic";
import type { Result } from "./types";

const stat = (m: number) => ({ mean: m, sd: m / 10, n: 8 });
const res = (mode: "full" | "summary"): Result => ({
  fps: mode === "full" ? 240 : 30, mode, steps: [], warnings: [], validation: { status: "not_validated" }, disclaimer: "x",
  summary: { mode, timing_resolution_ms: 4, n_contacts: 8, step_freq_hz: stat(4.5), step_length_m: stat(1.78), trunk_lean_td_deg: stat(12),
    gct_s: mode === "full" ? stat(0.098) : null, flight_before_s: mode === "full" ? stat(0.124) : null, overstride_m: mode === "full" ? stat(0.09) : null,
    shin_angle_td_deg: mode === "full" ? stat(80) : null, gct_asymmetry_pct: mode === "full" ? 3.2 : undefined },
});

describe("metricRows", () => {
  it("scales units and shows all metrics for a full run", () => {
    const m = Object.fromEntries(metricRows(res("full")).map((r) => [r.key, r]));
    expect(m.gct_s.value).toBe("98"); expect(m.gct_s.unit).toBe("ms");
    expect(m.overstride_m.value).toBe("9"); expect(m.step_length_m.value).toBe("1.78");
    expect(m.gct_asymmetry_pct.value).toBe("3");
    expect(Object.values(m).every((r) => r.avail)).toBe(true);
  });
  it("marks withheld contact metrics unavailable, never zero, in summary mode", () => {
    const m = Object.fromEntries(metricRows(res("summary")).map((r) => [r.key, r]));
    for (const k of ["gct_s", "flight_before_s", "overstride_m", "shin_angle_td_deg", "gct_asymmetry_pct"]) {
      expect(m[k].avail).toBe(false); expect(m[k].value).toBe("—"); expect(m[k].note).toMatch(/120 fps/);
    }
    expect(m.step_freq_hz.avail).toBe(true);
  });
  it("does not trust a timing metric the server sent in summary mode", () => {
    const r = res("summary"); r.summary.gct_s = stat(0.1);
    expect(metricRows(r).find((x) => x.key === "gct_s")!.avail).toBe(false);
  });
});

describe("calibration helpers", () => {
  it("maps fractions to original video pixels", () => expect(toVideoPx({ fx: 0.25, fy: 0.5 }, 1920, 1080)).toEqual([480, 540]));
  it("clamps pointer positions inside the frame", () => {
    const r = { left: 10, top: 10, width: 200, height: 100 };
    expect(pointInRect(-50, 500, r)).toEqual({ fx: 0, fy: 1 });
    expect(pointInRect(110, 60, r)).toEqual({ fx: 0.5, fy: 0.5 });
  });
  it("mirrors the server rules", () => {
    expect(calibrationProblem({ fx: .2, fy: .8 }, { fx: .25, fy: .8 }, 1920, 1080)).toMatch(/too close/);
    expect(calibrationProblem({ fx: .2, fy: .3 }, { fx: .8, fy: .8 }, 1920, 1080)).toMatch(/same line/);
    expect(calibrationProblem({ fx: .2, fy: .8 }, { fx: .8, fy: .81 }, 1920, 1080)).toBeNull();
  });
});

describe("stripGeometry", () => {
  const steps = [0, 53, 106, 160, 213].map((f, i) => ({ step: i + 1, side: (i % 2 ? "R" : "L") as "L" | "R", touchdown_frame: f, toe_off_frame: f + 23, touchdown_s: f / 240, gct_s: 0.096 }));
  it("draws one tick per frame and edges of one frame", () => {
    const g = stripGeometry(steps, 240);
    expect(g.ticks.length).toBe(241);
    expect(g.stances[0].bw - g.stances[0].w).toBeCloseTo(2 * 320 / 240);
  });
  it("makes a 30 fps contact visibly coarse relative to its edges", () => {
    const s30 = steps.map((s) => ({ ...s, touchdown_frame: Math.round(s.touchdown_frame / 8), toe_off_frame: Math.round(s.touchdown_frame / 8) + 3 }));
    const g = stripGeometry(s30, 30);
    expect(g.stances[0].bw / g.stances[0].w).toBeGreaterThan(1.6);
  });
  it("handles no steps", () => expect(stripGeometry([], 240).stances).toEqual([]));
});

describe("fmtMetric", () => {
  it("uses the same units as the summary", () => {
    expect(fmtMetric("overstride_m", 0.14)).toEqual({ label: "Foot ahead of hips", text: "14 cm" });
    expect(fmtMetric("gct_s", 0.0983).text).toBe("98 ms");
    expect(fmtMetric("gct_s", null).text).toBe("not measured");
  });
});
